// AgentionAI Gyro trellis (TQ2_T, TQK6, TQK7) MoE passes and block-128 Hadamard rotation.
// Tuned for Apple9 (M3 Max):
// - Both m8 and m32 MoE kernels run 256 threads/TG sharing one 8 KB codebook LUT (2 uint4 loads/thread, 2x fewer LUT
//   copies and TG launches): up computes two independent 128-column Hadamard blocks, down computes two independent
//   32-column x 4-way K-split blocks.
// - m8 kernels allocate only the 8 KB LUT (up to 4 TGs/core = 1024 threads/core) using float4 4-way ILP register GEMV.
// - m32 kernels dispatch small tiles (tile.rows <= 4) to noinline register GEMV and larger tiles (5..32 rows) to
//   direct Apple9 simdgroup_matrix (bfloat2 x half2 -> float2 via sgmatrix::mma_acc) over an 8 KB XOR-swizzled half
//   stage (8 simdgroups x 32 cols x 16 K = 8 KB; 16 KB total TG memory -> 2 TGs/core = 512 threads/core) with
//   next-block weight prefetch.
#pragma clang fp reassociate(off)
#include "metal/abi/GyroMoe.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/gyro_tq.h"
#include "metal/kernels/common/moe_expert_chunk.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/sgmatrix.h"
#include <metal_stdlib>

using namespace metal;

// Standalone block-128 normalized Sylvester Walsh-Hadamard transform: y = H_128(D x) / sqrt(128).
// Grid (width / 128, rows), 128 threads/TG.
kernel void gguf_rotate_b128(device const bfloat *input [[buffer(0)]], device const char *signs [[buffer(1)]],
                             device bfloat *output [[buffer(2)]], constant MoeGyroRotateParams &p [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[128];
  const uint col = group.x * 128u + tid;
  const ulong at = ulong(group.y) * p.width + col;
  float v = float(input[at]);
  if (p.has_signs) v *= float(signs[col]);
  output[at] = bfloat(gyro_hadamard128(v, buf, tid));
}

// Fused MoE row gather + block-128 Hadamard rotation into groupedInput for all routed tiles.
// Grid (max_tiles, width / 128), 128 threads/TG.
kernel void moe_gyro_gather_rotate_b128(device const bfloat *input [[buffer(0)]],
                                        device const uint *grouped_routes [[buffer(1)]],
                                        device const MoeTileDescriptor *tiles [[buffer(2)]],
                                        device const uint *tile_count [[buffer(3)]],
                                        device const char *signs [[buffer(4)]],
                                        device bfloat *grouped_input [[buffer(5)]],
                                        constant MoeGyroRotateParams &p [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  threadgroup float buf[128];
  const MoeTileDescriptor tile = tiles[group.x];
  const uint col = group.y * 128u + tid;
  const float sign = p.has_signs ? float(signs[col]) : 1.0f;
  const uint width = p.width, routes_per_row = p.rows;
  for (uint r = 0; r < tile.rows; ++r) {
    const uint dst_row = tile.first_row + r;
    const uint src_row = grouped_routes[dst_row] / routes_per_row;
    const float v = float(input[ulong(src_row) * width + col]) * sign;
    grouped_input[ulong(dst_row) * width + col] = bfloat(gyro_hadamard128(v, buf, tid));
  }
}

namespace {

// Vectorized 8 KB LUT cooperative load: 256 threads x 2 uint4 stores = 2048 uints.
inline void gyro_load_lut_256(threadgroup uint *lut, uint tid) {
  threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(lut);
  const uint i0 = tid * 4u, i1 = (tid + 256u) * 4u;
  dst[tid] = uint4(kGyroTqLut[i0], kGyroTqLut[i0 + 1u], kGyroTqLut[i0 + 2u], kGyroTqLut[i0 + 3u]);
  dst[tid + 256u] = uint4(kGyroTqLut[i1], kGyroTqLut[i1 + 1u], kGyroTqLut[i1 + 2u], kGyroTqLut[i1 + 3u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Register GEMV over blocks [b_begin, b_end) of 128 weights for 1 column per thread across up to R rows.
template <uint Fmt, ushort R>
inline void gyro_gemv_blocks(device const bfloat *x, uint live_rows, uint K, device const uchar *w0,
                             device const uchar *meta, uint column, uint b_begin, uint b_end,
                             threadgroup const uint *lut, thread float (&acc)[R]) {
  constexpr uint P0 = GyroBlock<Fmt>::P0;
  const uint groups = K / 32u, units = K / 128u;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device const uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * P0;
  device const uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * 2u;

  device const bfloat *row_ptr[R];
#pragma unroll
  for (ushort r = 0; r < R; ++r) row_ptr[r] = x + ulong(min(uint(r), live_rows - 1u)) * K;
#pragma unroll
  for (ushort r = 0; r < R; ++r) acc[r] = 0.0f;

  for (uint b = b_begin; b < b_end; ++b) {
    GyroBlock<Fmt> blk;
    blk.load(tw0 + ulong(4u * b) * QUANT_TILE_ROWS * P0, tmeta + ulong(b) * QUANT_TILE_ROWS * 2u);
    float4 bsum[R];
#pragma unroll
    for (ushort r = 0; r < R; ++r) bsum[r] = float4(0.0f);

#pragma unroll
    for (uint k = 0; k < 8u; ++k) {
      uint s[4];
      blk.states4(k, s);
      const float4 w0v = float4(gyro_step_weights(s[0], lut));
      const float4 w1v = float4(gyro_step_weights(s[1], lut));
      const float4 w2v = float4(gyro_step_weights(s[2], lut));
      const float4 w3v = float4(gyro_step_weights(s[3], lut));
      const uint x_off = b * 128u + k * 16u;
#pragma unroll
      for (ushort r = 0; r < R; ++r) {
        device const uint4 *xp = reinterpret_cast<device const uint4 *>(row_ptr[r] + x_off);
        const uint4 q0 = xp[0], q1 = xp[1];
        float4 sum = bsum[r];
        sum = fma(w0v, float4(as_type<bfloat4>(q0.xy)), sum);
        sum = fma(w1v, float4(as_type<bfloat4>(q0.zw)), sum);
        sum = fma(w2v, float4(as_type<bfloat4>(q1.xy)), sum);
        sum = fma(w3v, float4(as_type<bfloat4>(q1.zw)), sum);
        bsum[r] = sum;
      }
    }
    const float df = float(blk.d);
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      const float4 s4 = bsum[r];
      acc[r] = fma((s4.x + s4.y) + (s4.z + s4.w), df, acc[r]);
    }
  }
}

// 256-thread up GEMV (two independent 128-column Hadamard blocks sharing one 8 KB LUT).
template <uint Fmt, ushort R>
__attribute__((noinline)) void gyro_up_gemv(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                            device const uchar *w0, device const uchar *meta, uint origin, float scale,
                                            uint has_down_rot, device const char *down_signs, device bfloat *output,
                                            threadgroup uint *lut, uint tid) {
  const uint half_id = tid >> 7;
  const uint sub_tid = tid & 127u;
  const uint col_origin = origin + half_id * 128u;
  const bool live_col = col_origin < N;
  float acc[R];
  if (live_col) {
    gyro_gemv_blocks<Fmt, R>(x, live_rows, K, w0, meta, col_origin + sub_tid, 0u, K / 128u, lut, acc);
  } else {
#pragma unroll
    for (ushort r = 0; r < R; ++r) acc[r] = 0.0f;
  }
  const uint col = col_origin + sub_tid;
  const float sign = (has_down_rot && live_col) ? float(down_signs[col]) : 1.0f;
  threadgroup float *had_buf = reinterpret_cast<threadgroup float *>(lut) + half_id * 128u;
  if (has_down_rot) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    if (r >= live_rows) break;
    float v = live_col ? float(bfloat(ClampedSquare::value(acc[r] * scale))) : 0.0f;
    if (has_down_rot) v = gyro_hadamard128(v * sign, had_buf, sub_tid);
    if (live_col) output[ulong(first_row + r) * N + col] = bfloat(v);
  }
}

// 256-thread down GEMV (two independent 32-column x 4-way K-split blocks sharing one 8 KB LUT).
template <uint Fmt, ushort R>
__attribute__((noinline)) void gyro_down_gemv(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                              device const uchar *w0, device const uchar *meta, uint origin,
                                              float scale, device bfloat *output, threadgroup uint *lut, uint sg,
                                              uint lane) {
  const uint half_id = sg >> 2;
  const uint sub_sg = sg & 3u;
  const uint col_origin = origin + half_id * 32u;
  const bool live_col = col_origin < N;
  const uint total_blocks = K / 128u;
  const uint b_begin = (sub_sg * total_blocks) / GYRO_DOWN_PARTS;
  const uint b_end = ((sub_sg + 1u) * total_blocks) / GYRO_DOWN_PARTS;
  float acc[R];
  if (live_col) {
    gyro_gemv_blocks<Fmt, R>(x, live_rows, K, w0, meta, col_origin + lane, b_begin, b_end, lut, acc);
  } else {
#pragma unroll
    for (ushort r = 0; r < R; ++r) acc[r] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *red = reinterpret_cast<threadgroup float *>(lut) + half_id * (4u * 32u * R);
  if (live_col) {
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      if (r < live_rows) red[(sub_sg * 32u + lane) * R + r] = acc[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sub_sg != 0u || !live_col) return;
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    if (r >= live_rows) break;
    const float sum = red[(0u * 32u + lane) * R + r] + red[(1u * 32u + lane) * R + r] +
                      red[(2u * 32u + lane) * R + r] + red[(3u * 32u + lane) * R + r];
    output[ulong(first_row + r) * N + col_origin + lane] = bfloat(sum * scale);
  }
}

// Apple9 direct simdgroup_matrix tiled matmul (bfloat2 A x half2 B -> float2 C), 32 columns/simdgroup, K_SLICE = 16.
// Each of the 8 simdgroups stages its own 32x16 half weight tile (1 KB/sg -> 8 KB total + 8 KB LUT = 16 KB -> 2 TGs/core
// = 512 threads/core) with XOR chunk swizzling ((col >> 2) & 3) and next-block weight prefetch.
template <uint Fmt, ushort RB>
inline void gyro_sgmatrix_walk(device const bfloat *x, uint live_rows, uint K, device const uchar *w0,
                               device const uchar *meta, uint col_origin, uint b_begin, uint b_end,
                               threadgroup const uint *lut, threadgroup half *my_stage, uint lane,
                               thread float2 (&acc)[RB][4]) {
  constexpr uint P0 = GyroBlock<Fmt>::P0;
  const uint groups = K / 32u, units = K / 128u;
  const uint col = col_origin + lane;
  const uint plane_tile = col / QUANT_TILE_ROWS, plane_row = col % QUANT_TILE_ROWS;
  device const uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * P0;
  device const uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * 2u;

  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint w_swiz = (lane >> 2) & 3u;
  const uint k_elem = uint(l.fm) & 3u;
  const uint k_half = uint(l.fm) >> 2;
  uint bcol_swiz[4];
#pragma unroll
  for (uint c = 0; c < 4u; ++c) bcol_swiz[c] = ((c * 8u + uint(l.fn)) >> 2) & 3u;

  threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(my_stage + lane * 16u);
  device const bfloat *row_base[RB];
#pragma unroll
  for (ushort r = 0; r < RB; ++r) {
    row_base[r] = x + ulong(min(uint(r) * 8u + uint(l.fm), live_rows - 1u)) * K + l.fn;
  }
#pragma unroll
  for (ushort r = 0; r < RB; ++r)
#pragma unroll
    for (ushort c = 0; c < 4; ++c) acc[r][c] = float2(0.0f);

  GyroBlock<Fmt> blk;
  if (b_begin < b_end) blk.load(tw0 + ulong(4u * b_begin) * QUANT_TILE_ROWS * P0,
                                tmeta + ulong(b_begin) * QUANT_TILE_ROWS * 2u);

  for (uint b = b_begin; b < b_end; ++b) {
    const half4 dh = half4(blk.d);
#pragma unroll
    for (uint sub = 0; sub < 8u; ++sub) {
      uint s[4];
      blk.states4(sub, s);
      dst[0u ^ w_swiz] = gyro_step_weights(s[0], lut) * dh;
      dst[1u ^ w_swiz] = gyro_step_weights(s[1], lut) * dh;
      dst[2u ^ w_swiz] = gyro_step_weights(s[2], lut) * dh;
      dst[3u ^ w_swiz] = gyro_step_weights(s[3], lut) * dh;
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (sub == 7u && b + 1u < b_end) {
        blk.load(tw0 + ulong(4u * (b + 1u)) * QUANT_TILE_ROWS * P0,
                 tmeta + ulong(b + 1u) * QUANT_TILE_ROWS * 2u);
      }

      half2 bfrag[2][4];
#pragma unroll
      for (uint k = 0; k < 2u; ++k) {
        const uint k_chunk = k * 2u + k_half;
#pragma unroll
        for (uint c = 0; c < 4u; ++c) {
          const uint bcol = c * 8u + uint(l.fn);
          const uint k_swiz = ((k_chunk ^ bcol_swiz[c]) << 2) | k_elem;
          threadgroup const half *at = my_stage + bcol * 16u + k_swiz;
          bfrag[k][c] = half2(at[0], at[16]);
        }
      }
      const uint k_slice = b * 128u + sub * 16u;
#pragma unroll
      for (ushort r = 0; r < RB; ++r) {
        device const bfloat2 *ap = reinterpret_cast<device const bfloat2 *>(row_base[r] + k_slice);
        const bfloat2 a0 = ap[0], a1 = ap[4];
#pragma unroll
        for (uint c = 0; c < 4u; ++c) {
          sgmatrix::mma_acc(acc[r][c], a0, bfrag[0][c]);
          sgmatrix::mma_acc(acc[r][c], a1, bfrag[1][c]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <uint Fmt, ushort RB>
__attribute__((noinline)) void gyro_up_staged(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                              device const uchar *w0, device const uchar *meta, uint origin,
                                              float scale, uint has_down_rot, device const char *down_signs,
                                              device bfloat *output, threadgroup uint *lut, threadgroup half *stage_all,
                                              uint sg, uint lane, uint tid) {
  const uint half_id = sg >> 2;
  const uint sub_tid = tid & 127u;
  const uint col_origin = origin + half_id * 128u;
  const bool live_col = col_origin < N;

  float2 acc[RB][4];
  if (live_col) {
    gyro_sgmatrix_walk<Fmt, RB>(x, live_rows, K, w0, meta, origin + sg * 32u, 0u, K / 128u, lut, stage_all + sg * 512u,
                                lane, acc);
  } else {
#pragma unroll
    for (ushort r = 0; r < RB; ++r)
#pragma unroll
      for (ushort c = 0; c < 4; ++c) acc[r][c] = float2(0.0f);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  // stage_all is 8 KB = 2048 floats = exact 8 rows x 256 cols.
  threadgroup float *park = reinterpret_cast<threadgroup float *>(stage_all);
  threadgroup float *had_buf = reinterpret_cast<threadgroup float *>(lut) + half_id * 128u;
  const uint col = col_origin + sub_tid;
  const float sign = (has_down_rot && live_col) ? float(down_signs[col]) : 1.0f;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);

#pragma unroll
  for (ushort rb = 0; rb < RB; ++rb) {
    const uint r0 = uint(rb) * 8u;
    if (r0 >= live_rows) break;
    const uint slice = min(8u, live_rows - r0);
    if (live_col && uint(l.fm) < slice) {
#pragma unroll
      for (uint c = 0; c < 4u; ++c) {
        const uint idx = uint(l.fm) * 256u + sg * 32u + c * 8u + uint(l.fn);
        park[idx] = acc[rb][c].x;
        park[idx + 1u] = acc[rb][c].y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rr = 0; rr < slice; ++rr) {
      float v = live_col ? float(bfloat(ClampedSquare::value(park[rr * 256u + tid] * scale))) : 0.0f;
      if (has_down_rot) v = gyro_hadamard128(v * sign, had_buf, sub_tid);
      if (live_col) output[ulong(first_row + r0 + rr) * N + col] = bfloat(v);
    }
    if (rb + 1 < RB) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <uint Fmt, ushort RB>
__attribute__((noinline)) void gyro_down_staged(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                                device const uchar *w0, device const uchar *meta, uint origin,
                                                float scale, device bfloat *output, threadgroup uint *lut,
                                                threadgroup half *stage_all, uint sg, uint lane) {
  const uint half_id = sg >> 2;
  const uint sub_sg = sg & 3u;
  const uint col_origin = origin + half_id * 32u;
  const bool live_col = col_origin < N;
  const uint total_blocks = K / 128u;
  const uint b_begin = (sub_sg * total_blocks) / GYRO_DOWN_PARTS;
  const uint b_end = ((sub_sg + 1u) * total_blocks) / GYRO_DOWN_PARTS;

  float2 acc[RB][4];
  if (live_col) {
    gyro_sgmatrix_walk<Fmt, RB>(x, live_rows, K, w0, meta, col_origin, b_begin, b_end, lut, stage_all + sg * 512u, lane,
                                acc);
  } else {
#pragma unroll
    for (ushort r = 0; r < RB; ++r)
#pragma unroll
      for (ushort c = 0; c < 4; ++c) acc[r][c] = float2(0.0f);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  // lut is 8 KB = 2048 floats = exact 2 halves x 4 sub-sgs x 8 rows x 32 cols.
  threadgroup float *red = reinterpret_cast<threadgroup float *>(lut) + half_id * (4u * 8u * 32u);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);

#pragma unroll
  for (ushort rb = 0; rb < RB; ++rb) {
    const uint r0 = uint(rb) * 8u;
    if (r0 >= live_rows) break;
    const uint slice = min(8u, live_rows - r0);
    if (live_col && uint(l.fm) < slice) {
#pragma unroll
      for (uint c = 0; c < 4u; ++c) {
        const uint idx = (sub_sg * 8u + uint(l.fm)) * 32u + c * 8u + uint(l.fn);
        red[idx] = acc[rb][c].x;
        red[idx + 1u] = acc[rb][c].y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live_col) {
      for (uint rr = sub_sg; rr < slice; rr += GYRO_DOWN_PARTS) {
        const float sum = red[(0u * 8u + rr) * 32u + lane] + red[(1u * 8u + rr) * 32u + lane] +
                          red[(2u * 8u + rr) * 32u + lane] + red[(3u * 8u + rr) * 32u + lane];
        output[ulong(first_row + r0 + rr) * N + col_origin + lane] = bfloat(sum * scale);
      }
    }
    if (rb + 1 < RB) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct GyroExpertPlanes {
  device const uchar *w0;
  device const uchar *meta;
};
inline GyroExpertPlanes gyro_expert_planes(uint expert, uint projection, uint input_size, uint output_size,
                                           uint format, device const uint *slots, constant ulong *chunks,
                                           uint floor_slots, uint chunk_slots) {
  const MoeExpertChunk c = moe_expert_chunk(chunks, floor_slots, chunk_slots, slots[expert], projection);
  constant QuantFormat &f = kQuantFormats[format];
  const ulong tile_row = ulong(c.local) * output_size;
  const uint groups = input_size / 32u;
  const ulong tile_idx = tile_row / QUANT_TILE_ROWS;
  return {c.w0 + tile_idx * groups * QUANT_TILE_ROWS * f.plane0_bytes,
          c.meta + tile_idx * (groups / f.meta_groups) * QUANT_TILE_ROWS * f.meta_bytes};
}

} // namespace

template <uint Fmt>
kernel void moe_gyro_m8_up(device const bfloat *input [[buffer(0)]],
                           device const MoeTileDescriptor *tiles [[buffer(1)]],
                           device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                           device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
                           device const char *down_signs [[buffer(6)]], constant MoeGyroUpParams &p [[buffer(7)]],
                           constant ulong *chunks [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup uint lut[2048];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  gyro_load_lut_256(lut, tid);
  const MoeTileDescriptor tile = tiles[t];
  const GyroExpertPlanes s =
      gyro_expert_planes(tile.expert, 1u, p.input_size, p.output_size, Fmt, slots, chunks, p.floor_slots, p.chunk_slots);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1u);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const uint origin = group.x * GYRO_UP_COLUMNS;
  if (tile.rows == 1u)
    gyro_up_gemv<Fmt, 1>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
  else if (tile.rows == 2u)
    gyro_up_gemv<Fmt, 2>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
  else if (tile.rows == 3u)
    gyro_up_gemv<Fmt, 3>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
  else if (tile.rows == 4u)
    gyro_up_gemv<Fmt, 4>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
  else
    gyro_up_gemv<Fmt, 8>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
}

template <uint Fmt>
kernel void moe_gyro_m32_up(device const bfloat *input [[buffer(0)]],
                            device const MoeTileDescriptor *tiles [[buffer(1)]],
                            device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                            device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
                            device const char *down_signs [[buffer(6)]], constant MoeGyroUpParams &p [[buffer(7)]],
                            constant ulong *chunks [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup uint lut[2048];
  alignas(16) threadgroup half stage[8 * 512];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const uint tid = simd_group * 32u + simd_lane;
  gyro_load_lut_256(lut, tid);
  const MoeTileDescriptor tile = tiles[t];
  const GyroExpertPlanes s =
      gyro_expert_planes(tile.expert, 1u, p.input_size, p.output_size, Fmt, slots, chunks, p.floor_slots, p.chunk_slots);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1u);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const uint origin = group.x * GYRO_UP_COLUMNS;
  if (tile.rows == 1u)
    gyro_up_gemv<Fmt, 1>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
  else if (tile.rows == 2u)
    gyro_up_gemv<Fmt, 2>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
  else if (tile.rows == 3u)
    gyro_up_gemv<Fmt, 3>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
  else if (tile.rows == 4u)
    gyro_up_gemv<Fmt, 4>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                         p.has_down_rot, down_signs, output, lut, tid);
  else if (tile.rows <= 8u)
    gyro_up_staged<Fmt, 1>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           p.has_down_rot, down_signs, output, lut, stage, simd_group, simd_lane, tid);
  else if (tile.rows <= 16u)
    gyro_up_staged<Fmt, 2>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           p.has_down_rot, down_signs, output, lut, stage, simd_group, simd_lane, tid);
  else if (tile.rows <= 24u)
    gyro_up_staged<Fmt, 3>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           p.has_down_rot, down_signs, output, lut, stage, simd_group, simd_lane, tid);
  else
    gyro_up_staged<Fmt, 4>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           p.has_down_rot, down_signs, output, lut, stage, simd_group, simd_lane, tid);
}

template <uint Fmt>
kernel void moe_gyro_m8_down(device const bfloat *input [[buffer(0)]],
                             device const MoeTileDescriptor *tiles [[buffer(1)]],
                             device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                             device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
                             constant MoeGyroDownParams &p [[buffer(6)]], constant ulong *chunks [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup uint lut[2048];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  gyro_load_lut_256(lut, simd_group * 32u + simd_lane);
  const MoeTileDescriptor tile = tiles[t];
  const GyroExpertPlanes s =
      gyro_expert_planes(tile.expert, 2u, p.input_size, p.output_size, Fmt, slots, chunks, p.floor_slots, p.chunk_slots);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2u);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const uint origin = group.x * GYRO_DOWN_COLUMNS;
  if (tile.rows == 1u)
    gyro_down_gemv<Fmt, 1>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
  else if (tile.rows == 2u)
    gyro_down_gemv<Fmt, 2>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
  else if (tile.rows == 3u)
    gyro_down_gemv<Fmt, 3>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
  else if (tile.rows == 4u)
    gyro_down_gemv<Fmt, 4>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
  else
    gyro_down_gemv<Fmt, 8>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
}

template <uint Fmt>
kernel void moe_gyro_m32_down(device const bfloat *input [[buffer(0)]],
                              device const MoeTileDescriptor *tiles [[buffer(1)]],
                              device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                              device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
                              constant MoeGyroDownParams &p [[buffer(6)]], constant ulong *chunks [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint simd_lane [[thread_index_in_simdgroup]],
                              uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup uint lut[2048];
  alignas(16) threadgroup half stage[8 * 512];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  gyro_load_lut_256(lut, simd_group * 32u + simd_lane);
  const MoeTileDescriptor tile = tiles[t];
  const GyroExpertPlanes s =
      gyro_expert_planes(tile.expert, 2u, p.input_size, p.output_size, Fmt, slots, chunks, p.floor_slots, p.chunk_slots);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2u);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const uint origin = group.x * GYRO_DOWN_COLUMNS;
  if (tile.rows == 1u)
    gyro_down_gemv<Fmt, 1>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
  else if (tile.rows == 2u)
    gyro_down_gemv<Fmt, 2>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
  else if (tile.rows == 3u)
    gyro_down_gemv<Fmt, 3>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
  else if (tile.rows == 4u)
    gyro_down_gemv<Fmt, 4>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                           output, lut, simd_group, simd_lane);
  else if (tile.rows <= 8u)
    gyro_down_staged<Fmt, 1>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                             output, lut, stage, simd_group, simd_lane);
  else if (tile.rows <= 16u)
    gyro_down_staged<Fmt, 2>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                             output, lut, stage, simd_group, simd_lane);
  else if (tile.rows <= 24u)
    gyro_down_staged<Fmt, 3>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                             output, lut, stage, simd_group, simd_lane);
  else
    gyro_down_staged<Fmt, 4>(x, tile.rows, tile.first_row, p.input_size, p.output_size, s.w0, s.meta, origin, scale,
                             output, lut, stage, simd_group, simd_lane);
}

#define GYRO_MOE_KERNELS(Fmt, Name)                                                                                  \
  template [[host_name("moe_gyro_m8_up_" #Name)]] kernel decltype(moe_gyro_m8_up<Fmt>) moe_gyro_m8_up<Fmt>;          \
  template [[host_name("moe_gyro_m32_up_" #Name)]] kernel decltype(moe_gyro_m32_up<Fmt>) moe_gyro_m32_up<Fmt>;       \
  template [[host_name("moe_gyro_m8_down_" #Name)]] kernel decltype(moe_gyro_m8_down<Fmt>) moe_gyro_m8_down<Fmt>;    \
  template [[host_name("moe_gyro_m32_down_" #Name)]] kernel decltype(moe_gyro_m32_down<Fmt>) moe_gyro_m32_down<Fmt>;

GYRO_MOE_KERNELS(GGUF_FMT_TQ2T, tq2t)
GYRO_MOE_KERNELS(GGUF_FMT_TQK6, tqk6)
GYRO_MOE_KERNELS(GGUF_FMT_TQK7, tqk7)
#undef GYRO_MOE_KERNELS
