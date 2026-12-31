// EXL3 dense linear kernels: block-128 input rotation, register GEMV decode (single-pass and split-K), and direct
// Apple9 simdgroup_matrix prefill (4 KB TG memory, fused output block-128 Hadamard * svh + epilogue).
#pragma clang fp reassociate(off)
#include "metal/abi/Exl3.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/exl3.h"
#include "metal/kernels/common/sgmatrix.h"
#include <metal_stdlib>

using namespace metal;

// Input transform: rot[row, col] = H_128(input[row, col] * suh[col]).
// Grid: (width / 128, rows, 1), TG: (128, 1, 1).
kernel void exl3_rotate_in(device const bfloat *input [[buffer(0)]], device const half *suh [[buffer(1)]],
                           device bfloat *output [[buffer(2)]], constant Exl3RotateParams &p [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[EXL3_HAD_DIM];
  const uint col = group.x * EXL3_HAD_DIM + tid;
  const ulong at = ulong(group.y) * p.width + col;
  const float v = float(input[at]) * float(suh[col]);
  output[at] = bfloat(exl3_hadamard128(v, buf, tid));
}

namespace {

// Block-128 WHT across a 256-thread TG where threads 0..127 hold the 128 values in `buf[0..127]`.
// All 256 threads hit every barrier in lockstep.
inline float exl3_hadamard128_tg256(threadgroup float *buf, uint tid) {
  float v = tid < 128u ? hadamard32(buf[tid], tid & 31u) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) buf[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) {
    const float peer = buf[tid ^ 32u];
    v = (tid & 32u) ? peer - v : v + peer;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) buf[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) {
    const float peer = buf[tid ^ 64u];
    v = (tid & 64u) ? peer - v : v + peer;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return v * kExl3Had128Scale;
}

inline void exl3_store_elem(device void *output, device const bfloat *residual, ulong dst_idx, float val,
                            uint epilogue) {
  if (epilogue == Exl3EpilogueFloat32) {
    reinterpret_cast<device float *>(output)[dst_idx] = val;
  } else if (epilogue == Exl3EpilogueResidual) {
    reinterpret_cast<device bfloat *>(output)[dst_idx] = bfloat(val + float(residual[dst_idx]));
  } else if (epilogue == Exl3EpilogueClampedSquare) {
    reinterpret_cast<device bfloat *>(output)[dst_idx] = bfloat(ClampedSquare::value(val));
  } else if (epilogue == Exl3EpilogueUpWithGate) {
    reinterpret_cast<device bfloat *>(output)[dst_idx] = bfloat(splash_silu(float(residual[dst_idx])) * val);
  } else {
    reinterpret_cast<device bfloat *>(output)[dst_idx] = bfloat(val);
  }
}

// Multi-row register GEMV over 16x16 tiles tk in [tk_begin, tk_end) for one 16-column strip (one simdgroup).
// Lane `lane` accumulates 4 K-rows per tile across column pair (col0, col0 + 8) for up to R rows.
template <uint Codebook, ushort R>
inline void exl3_strip_gemv(device const bfloat *x_rot, uint live_rows, uint K, uint out_tiles, uint tn, uint n_hw,
                            device const uint *trellis, uint tk_begin, uint tk_end, uint lane,
                            thread float (&acc0)[R], thread float (&acc1)[R]) {
  const uint nwords = n_hw >> 1u;
  const uint row0 = (lane & 3u) * 2u;
  device const bfloat *row_ptr[R];
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    row_ptr[r] = x_rot + ulong(min(uint(r), live_rows - 1u)) * K + row0;
    acc0[r] = 0.0f;
    acc1[r] = 0.0f;
  }
  for (uint tk = tk_begin; tk < tk_end; ++tk) {
    device const uint *tw = trellis + (ulong(tk) * out_tiles + tn) * nwords;
    uint cw[8];
    exl3_lane_codewords(tw, n_hw, lane, cw);
    const float2 v0 = float2(exl3_decode2<Codebook>(uint2(cw[0], cw[1])));
    const float2 v1 = float2(exl3_decode2<Codebook>(uint2(cw[2], cw[3])));
    const float2 v2 = float2(exl3_decode2<Codebook>(uint2(cw[4], cw[5])));
    const float2 v3 = float2(exl3_decode2<Codebook>(uint2(cw[6], cw[7])));
    const uint kbase = tk * 16u;
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      device const bfloat *xr = row_ptr[r] + kbase;
      const float x0 = float(xr[0]), x1 = float(xr[1]), x8 = float(xr[8]), x9 = float(xr[9]);
      acc0[r] = fma(x0, v0.x, fma(x1, v0.y, fma(x8, v1.x, fma(x9, v1.y, acc0[r]))));
      acc1[r] = fma(x0, v2.x, fma(x1, v2.y, fma(x8, v3.x, fma(x9, v3.y, acc1[r]))));
    }
  }
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    acc0[r] += simd_shuffle_xor(acc0[r], 1u);
    acc0[r] += simd_shuffle_xor(acc0[r], 2u);
    acc1[r] += simd_shuffle_xor(acc1[r], 1u);
    acc1[r] += simd_shuffle_xor(acc1[r], 2u);
  }
}

// Single-pass decode (splits == 1): computes [first_row .. first_row + live_rows) for one 128-col output block
// and fuses H_128 * svh + epilogue in threadgroup memory.
template <uint Codebook, ushort R>
__attribute__((noinline)) void exl3_linear_decode_rows(device const bfloat *x_rot, uint first_row, uint live_rows,
                                                       uint K, uint N, uint out_stride, uint col_offset, uint n_hw,
                                                       uint epilogue, device const uint *trellis,
                                                       device const half *svh, device void *output,
                                                       device const bfloat *residual, threadgroup float *out_buf,
                                                       uint block_idx, uint sg, uint lane) {
  const uint out_tiles = N >> 4u;
  const uint tn = block_idx * 8u + sg;
  const uint col0 = lane >> 2u;
  const uint tid = sg * 32u + lane;
  float acc0[R], acc1[R];
  exl3_strip_gemv<Codebook, R>(x_rot + ulong(first_row) * K, live_rows, K, out_tiles, tn, n_hw, trellis, 0u, K >> 4u,
                               lane, acc0, acc1);
  const uint out_block = block_idx * EXL3_OUTPUT_BLOCK;
  const float scale = tid < EXL3_OUTPUT_BLOCK ? float(svh[out_block + tid]) : 0.0f;
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    if (r >= live_rows) break;
    if ((lane & 3u) == 0u) {
      out_buf[sg * 16u + col0] = acc0[r];
      out_buf[sg * 16u + col0 + 8u] = acc1[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = exl3_hadamard128_tg256(out_buf, tid);
    if (tid < EXL3_OUTPUT_BLOCK) {
      const ulong dst = ulong(first_row + r) * out_stride + col_offset + out_block + tid;
      exl3_store_elem(output, residual, dst, v * scale, epilogue);
    }
  }
}

// Split-K pass 1: writes unrotated fp32 partials[split, row, col] for one K slice.
template <uint Codebook, ushort R>
__attribute__((noinline)) void exl3_linear_split_rows(device const bfloat *x_rot, uint live_rows, uint K, uint N,
                                                      uint n_hw, uint split, uint splits, device const uint *trellis,
                                                      device float *partials, uint block_idx, uint sg, uint lane) {
  const uint in_tiles = K >> 4u;
  const uint tk_begin = (split * in_tiles) / splits;
  const uint tk_end = ((split + 1u) * in_tiles) / splits;
  const uint out_tiles = N >> 4u;
  const uint tn = block_idx * 8u + sg;
  const uint col0 = lane >> 2u;
  float acc0[R], acc1[R];
  exl3_strip_gemv<Codebook, R>(x_rot, live_rows, K, out_tiles, tn, n_hw, trellis, tk_begin, tk_end, lane, acc0, acc1);
  if ((lane & 3u) != 0u) return;
  const uint base_col = block_idx * EXL3_OUTPUT_BLOCK + sg * 16u;
  device float *dst_split = partials + ulong(split) * live_rows * N;
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    if (r >= live_rows) break;
    dst_split[ulong(r) * N + base_col + col0] = acc0[r];
    dst_split[ulong(r) * N + base_col + col0 + 8u] = acc1[r];
  }
}

// Direct Apple9 simdgroup_matrix prefill over one 128-col output block x (RB * 8) rows.
// Uses only 4 KB TG memory (8 simdgroups x 16x16 half = 4 KB, reused as 8x128 float park in epilogue).
template <uint Codebook, ushort RB>
__attribute__((noinline)) void exl3_linear_prefill_tile(device const bfloat *x_rot, uint first_row, uint live_rows,
                                                        uint K, uint N, uint out_stride, uint col_offset, uint n_hw,
                                                        uint epilogue, device const uint *trellis,
                                                        device const half *svh, device void *output,
                                                        device const bfloat *residual, threadgroup half *stage_all,
                                                        uint block_idx, uint sg, uint lane) {
  const uint in_tiles = K >> 4u;
  const uint out_tiles = N >> 4u;
  const uint tn = block_idx * 8u + sg;
  const uint nwords = n_hw >> 1u;
  const uint row0 = (lane & 3u) * 2u;
  const uint col0 = lane >> 2u;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  threadgroup half *my_stage = stage_all + sg * 256u;

  device const bfloat *x_base = x_rot + ulong(first_row) * K;
  device const bfloat *row_ptr[RB];
#pragma unroll
  for (ushort r = 0; r < RB; ++r) {
    row_ptr[r] = x_base + ulong(min(uint(r) * 8u + uint(l.fm), live_rows - 1u)) * K + l.fn;
  }
  float2 acc[RB][2];
#pragma unroll
  for (ushort r = 0; r < RB; ++r) {
    acc[r][0] = float2(0.0f);
    acc[r][1] = float2(0.0f);
  }

  for (uint tk = 0u; tk < in_tiles; ++tk) {
    device const uint *tw = trellis + (ulong(tk) * out_tiles + tn) * nwords;
    uint cw[8];
    exl3_lane_codewords(tw, n_hw, lane, cw);
    const half2 v0 = exl3_decode2<Codebook>(uint2(cw[0], cw[1]));
    const half2 v1 = exl3_decode2<Codebook>(uint2(cw[2], cw[3]));
    const half2 v2 = exl3_decode2<Codebook>(uint2(cw[4], cw[5]));
    const half2 v3 = exl3_decode2<Codebook>(uint2(cw[6], cw[7]));
    my_stage[(row0 + 0u) * 16u + (col0 + 0u)] = v0.x;
    my_stage[(row0 + 1u) * 16u + (col0 + 0u)] = v0.y;
    my_stage[(row0 + 8u) * 16u + (col0 + 0u)] = v1.x;
    my_stage[(row0 + 9u) * 16u + (col0 + 0u)] = v1.y;
    my_stage[(row0 + 0u) * 16u + (col0 + 8u)] = v2.x;
    my_stage[(row0 + 1u) * 16u + (col0 + 8u)] = v2.y;
    my_stage[(row0 + 8u) * 16u + (col0 + 8u)] = v3.x;
    my_stage[(row0 + 9u) * 16u + (col0 + 8u)] = v3.y;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // W_inner is [16 K][16 N] row-major, so B[l.fm][l.fn..l.fn+1] is a single aligned half2 load.
    const half2 b00 = *reinterpret_cast<threadgroup const half2 *>(my_stage + uint(l.fm) * 16u + uint(l.fn));
    const half2 b01 = *reinterpret_cast<threadgroup const half2 *>(my_stage + uint(l.fm) * 16u + 8u + uint(l.fn));
    const half2 b10 = *reinterpret_cast<threadgroup const half2 *>(my_stage + (8u + uint(l.fm)) * 16u + uint(l.fn));
    const half2 b11 = *reinterpret_cast<threadgroup const half2 *>(my_stage + (8u + uint(l.fm)) * 16u + 8u + uint(l.fn));
    const uint k_slice = tk * 16u;
#pragma unroll
    for (ushort r = 0; r < RB; ++r) {
      device const bfloat2 *ap = reinterpret_cast<device const bfloat2 *>(row_ptr[r] + k_slice);
      const bfloat2 a0 = ap[0], a1 = ap[4];
      sgmatrix::mma_acc(acc[r][0], a0, b00);
      sgmatrix::mma_acc(acc[r][1], a0, b01);
      sgmatrix::mma_acc(acc[r][0], a1, b10);
      sgmatrix::mma_acc(acc[r][1], a1, b11);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Reuse the 4 KB stage as park[8][128] float (exact 4096 bytes), transforming 2 rows at a time across 256 threads.
  threadgroup float *park = reinterpret_cast<threadgroup float *>(stage_all);
  const uint tid = sg * 32u + lane;
  const uint half_id = tid >> 7u;
  const uint sub_tid = tid & 127u;
  const uint out_block = block_idx * EXL3_OUTPUT_BLOCK;
  const float scale = float(svh[out_block + sub_tid]);

#pragma unroll
  for (ushort rb = 0; rb < RB; ++rb) {
    const uint r0 = uint(rb) * 8u;
    if (r0 >= live_rows) break;
    const uint slice = min(8u, live_rows - r0);
    if (uint(l.fm) < slice) {
      const uint base = uint(l.fm) * 128u + sg * 16u + uint(l.fn);
      park[base + 0u] = acc[rb][0].x;
      park[base + 1u] = acc[rb][0].y;
      park[base + 8u] = acc[rb][1].x;
      park[base + 9u] = acc[rb][1].y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Transform two rows per iteration (threads 0..127 -> row rr, threads 128..255 -> row rr + 1) using separate
    // 128-float slices of park (rows 0..1 use park[0..255], etc., so in-place WHT never clobbers unread rows!).
    for (uint rr = 0u; rr < slice; rr += 2u) {
      const uint my_r = rr + half_id;
      const bool live_r = my_r < slice;
      threadgroup float *rbuf = park + my_r * 128u;
      float v = live_r ? hadamard32(rbuf[sub_tid], sub_tid & 31u) : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live_r) rbuf[sub_tid] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live_r) {
        const float peer = rbuf[sub_tid ^ 32u];
        v = (sub_tid & 32u) ? peer - v : v + peer;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live_r) rbuf[sub_tid] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live_r) {
        const float peer = rbuf[sub_tid ^ 64u];
        v = (sub_tid & 64u) ? peer - v : v + peer;
        const ulong dst = ulong(first_row + r0 + my_r) * out_stride + col_offset + out_block + sub_tid;
        exl3_store_elem(output, residual, dst, v * kExl3Had128Scale * scale, epilogue);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

} // namespace

// Single-pass decode kernel (splits == 1). Grid: (N / 128, ceil(rows / 8), 1), TG: (256, 1, 1).
template <uint Codebook>
kernel void exl3_linear_decode(device const bfloat *x_rot [[buffer(0)]], device const uint *trellis [[buffer(1)]],
                               device const half *svh [[buffer(2)]], device void *output [[buffer(3)]],
                               device const bfloat *residual [[buffer(4)]], constant Exl3LinearParams &p [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float out_buf[EXL3_OUTPUT_BLOCK];
  const uint first_row = group.y * 8u;
  if (first_row >= p.rows) return;
  const uint live = min(8u, p.rows - first_row);
  if (live == 1u)
    exl3_linear_decode_rows<Codebook, 1>(x_rot, first_row, live, p.input_size, p.output_size, p.out_stride,
                                         p.col_offset, p.n_halfwords, p.epilogue, trellis, svh, output, residual,
                                         out_buf, group.x, simd_group, simd_lane);
  else if (live == 2u)
    exl3_linear_decode_rows<Codebook, 2>(x_rot, first_row, live, p.input_size, p.output_size, p.out_stride,
                                         p.col_offset, p.n_halfwords, p.epilogue, trellis, svh, output, residual,
                                         out_buf, group.x, simd_group, simd_lane);
  else if (live <= 4u)
    exl3_linear_decode_rows<Codebook, 4>(x_rot, first_row, live, p.input_size, p.output_size, p.out_stride,
                                         p.col_offset, p.n_halfwords, p.epilogue, trellis, svh, output, residual,
                                         out_buf, group.x, simd_group, simd_lane);
  else
    exl3_linear_decode_rows<Codebook, 8>(x_rot, first_row, live, p.input_size, p.output_size, p.out_stride,
                                         p.col_offset, p.n_halfwords, p.epilogue, trellis, svh, output, residual,
                                         out_buf, group.x, simd_group, simd_lane);
}

// Split-K pass 1 (splits > 1, rows <= 8). Grid: (N / 128, splits, 1), TG: (256, 1, 1).
template <uint Codebook>
kernel void exl3_linear_split(device const bfloat *x_rot [[buffer(0)]], device const uint *trellis [[buffer(1)]],
                              device float *partials [[buffer(2)]], constant Exl3LinearParams &p [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint simd_lane [[thread_index_in_simdgroup]],
                              uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (p.rows == 1u)
    exl3_linear_split_rows<Codebook, 1>(x_rot, p.rows, p.input_size, p.output_size, p.n_halfwords, group.y, p.splits,
                                        trellis, partials, group.x, simd_group, simd_lane);
  else if (p.rows == 2u)
    exl3_linear_split_rows<Codebook, 2>(x_rot, p.rows, p.input_size, p.output_size, p.n_halfwords, group.y, p.splits,
                                        trellis, partials, group.x, simd_group, simd_lane);
  else if (p.rows <= 4u)
    exl3_linear_split_rows<Codebook, 4>(x_rot, p.rows, p.input_size, p.output_size, p.n_halfwords, group.y, p.splits,
                                        trellis, partials, group.x, simd_group, simd_lane);
  else
    exl3_linear_split_rows<Codebook, 8>(x_rot, p.rows, p.input_size, p.output_size, p.n_halfwords, group.y, p.splits,
                                        trellis, partials, group.x, simd_group, simd_lane);
}

// Split-K pass 2: reduces partials[0..splits-1], applies H_128 * svh + epilogue.
// Grid: (N / 128, rows, 1), TG: (128, 1, 1).
kernel void exl3_linear_finish(device const float *partials [[buffer(0)]], device const half *svh [[buffer(1)]],
                               device void *output [[buffer(2)]], device const bfloat *residual [[buffer(3)]],
                               constant Exl3LinearParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[EXL3_OUTPUT_BLOCK];
  const uint row = group.y;
  const uint col = group.x * EXL3_OUTPUT_BLOCK + tid;
  float sum = 0.0f;
  const ulong stride = ulong(p.rows) * p.output_size;
  const ulong base = ulong(row) * p.output_size + col;
  for (uint s = 0u; s < p.splits; ++s) sum += partials[ulong(s) * stride + base];
  const float v = exl3_hadamard128(sum, buf, tid) * float(svh[col]);
  const ulong dst = ulong(row) * p.out_stride + p.col_offset + col;
  exl3_store_elem(output, residual, dst, v, p.epilogue);
}

// Prefill kernel (rows > 8). Grid: (N / 128, ceil(rows / 32), 1), TG: (256, 1, 1).
template <uint Codebook>
kernel void exl3_linear_prefill(device const bfloat *x_rot [[buffer(0)]], device const uint *trellis [[buffer(1)]],
                                device const half *svh [[buffer(2)]], device void *output [[buffer(3)]],
                                device const bfloat *residual [[buffer(4)]], constant Exl3LinearParams &p [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[8 * 256];
  const uint first_row = group.y * EXL3_PREFILL_ROWS;
  if (first_row >= p.rows) return;
  const uint live = min(EXL3_PREFILL_ROWS, p.rows - first_row);
  if (live <= 8u)
    exl3_linear_prefill_tile<Codebook, 1>(x_rot, first_row, live, p.input_size, p.output_size, p.out_stride,
                                          p.col_offset, p.n_halfwords, p.epilogue, trellis, svh, output, residual,
                                          stage, group.x, simd_group, simd_lane);
  else if (live <= 16u)
    exl3_linear_prefill_tile<Codebook, 2>(x_rot, first_row, live, p.input_size, p.output_size, p.out_stride,
                                          p.col_offset, p.n_halfwords, p.epilogue, trellis, svh, output, residual,
                                          stage, group.x, simd_group, simd_lane);
  else if (live <= 24u)
    exl3_linear_prefill_tile<Codebook, 3>(x_rot, first_row, live, p.input_size, p.output_size, p.out_stride,
                                          p.col_offset, p.n_halfwords, p.epilogue, trellis, svh, output, residual,
                                          stage, group.x, simd_group, simd_lane);
  else
    exl3_linear_prefill_tile<Codebook, 4>(x_rot, first_row, live, p.input_size, p.output_size, p.out_stride,
                                          p.col_offset, p.n_halfwords, p.epilogue, trellis, svh, output, residual,
                                          stage, group.x, simd_group, simd_lane);
}

#define EXL3_LINEAR_KERNELS(Cb, Name)                                                                                  \
  template [[host_name("exl3_linear_decode_" #Name)]] kernel decltype(exl3_linear_decode<Cb>) exl3_linear_decode<Cb>;  \
  template [[host_name("exl3_linear_split_" #Name)]] kernel decltype(exl3_linear_split<Cb>) exl3_linear_split<Cb>;     \
  template [[host_name("exl3_linear_prefill_" #Name)]] kernel decltype(exl3_linear_prefill<Cb>)                        \
      exl3_linear_prefill<Cb>;

EXL3_LINEAR_KERNELS(Exl3Mul1, mul1)
EXL3_LINEAR_KERNELS(Exl3Mcg, mcg)
#undef EXL3_LINEAR_KERNELS
