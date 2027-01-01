// EXL3 dense linear kernels: block-128 input rotation, register GEMV decode (rows 1..4), and direct register-only
// Apple9 simdgroup_matrix (rows 5..32, zero K-loop TG staging or barriers, zero-barrier single-simdgroup WHT epilogue).
#pragma clang fp reassociate(off)
#include "metal/abi/Exl3.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/exl3.h"
#include "metal/kernels/common/sgmatrix.h"
#include <metal_stdlib>

using namespace metal;

constant uint kExl3Rate [[function_constant(EXL3_CONSTANT_RATE)]];
constant bool kExl3RateDefined = is_function_constant_defined(kExl3Rate);

// Input transform: rot[row, col] = H_128(input[row, col] * suh[col]). Zero-barrier single-simdgroup WHT.
// Grid: (width / 128, rows, 1), TG: (32, 1, 1).
kernel void exl3_rotate_in(device const bfloat *input [[buffer(0)]], device const half *suh [[buffer(1)]],
                           device bfloat *output [[buffer(2)]], constant Exl3RotateParams &p [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint col = group.x * EXL3_HAD_DIM + lane;
  const ulong at = ulong(group.y) * p.width + col;
  float4 v(float(input[at]) * float(suh[col]), float(input[at + 32u]) * float(suh[col + 32u]),
           float(input[at + 64u]) * float(suh[col + 64u]), float(input[at + 96u]) * float(suh[col + 96u]));
  v = hadamard4(hadamard32(v, lane)) * kExl3Had128Scale;
  output[at] = bfloat(v.x);
  output[at + 32u] = bfloat(v.y);
  output[at + 64u] = bfloat(v.z);
  output[at + 96u] = bfloat(v.w);
}

namespace {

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

// Single-simdgroup 128-point WHT + svh + epilogue store for one row (zero threadgroup barriers).
inline void exl3_finish_row_sg(threadgroup const float *row_buf, device const half *svh, device void *output,
                               device const bfloat *residual, uint row, uint out_stride, uint col_offset,
                               uint out_block, uint epilogue, uint lane) {
  float4 v(row_buf[lane], row_buf[32u + lane], row_buf[64u + lane], row_buf[96u + lane]);
  v = hadamard4(hadamard32(v, lane)) * kExl3Had128Scale;
  const ulong base = ulong(row) * out_stride + col_offset + out_block + lane;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const float val = v[j] * float(svh[out_block + j * 32u + lane]);
    exl3_store_elem(output, residual, base + j * 32u, val, epilogue);
  }
}

// Multi-row register GEMV over 16x16 tiles tk in [tk_begin, tk_end) for one 16-column strip (one simdgroup).
// Register-lean: no row_ptr[R] array, half2 decoded weights, running tile pointer.
template <uint Codebook, ushort R>
inline void exl3_strip_gemv(device const bfloat *x_rot, uint live_rows, uint K, uint tn, uint n_hw,
                            device const uint *trellis, uint tk_begin, uint tk_end, uint lane,
                            thread float (&acc0)[R], thread float (&acc1)[R]) {
  const uint rate = kExl3RateDefined ? kExl3Rate : 0u;
  const uint in_tiles = K >> 4u;
  const uint nwords = (rate ? rate : n_hw) >> 1u;
  device const uint *tw = trellis + (ulong(tn) * in_tiles + tk_begin) * nwords;
  device const bfloat *x_base = x_rot + (lane & 3u) * 2u;
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    acc0[r] = 0.0f;
    acc1[r] = 0.0f;
  }
  for (uint tk = tk_begin; tk < tk_end; ++tk, tw += nwords) {
    uint cw[8];
    exl3_lane_codewords_fc(tw, n_hw, rate, lane, cw);
    const uint kbase = tk * 16u;
    if constexpr (R == 1) {
      device const bfloat2 *x2 = reinterpret_cast<device const bfloat2 *>(x_base + kbase);
      const float2 xa = float2(x2[0]), xb = float2(x2[4]);
      const float2 v0 = float2(exl3_decode2<Codebook>(uint2(cw[0], cw[1])));
      const float2 v1 = float2(exl3_decode2<Codebook>(uint2(cw[2], cw[3])));
      acc0[0] = fma(xa.x, v0.x, fma(xa.y, v0.y, fma(xb.x, v1.x, fma(xb.y, v1.y, acc0[0]))));
      const float2 v2 = float2(exl3_decode2<Codebook>(uint2(cw[4], cw[5])));
      const float2 v3 = float2(exl3_decode2<Codebook>(uint2(cw[6], cw[7])));
      acc1[0] = fma(xa.x, v2.x, fma(xa.y, v2.y, fma(xb.x, v3.x, fma(xb.y, v3.y, acc1[0]))));
    } else {
      const half2 v0 = exl3_decode2<Codebook>(uint2(cw[0], cw[1]));
      const half2 v1 = exl3_decode2<Codebook>(uint2(cw[2], cw[3]));
      const half2 v2 = exl3_decode2<Codebook>(uint2(cw[4], cw[5]));
      const half2 v3 = exl3_decode2<Codebook>(uint2(cw[6], cw[7]));
#pragma unroll
      for (ushort r = 0; r < R; ++r) {
        const uint row = min(uint(r), live_rows - 1u);
        device const bfloat2 *x2 = reinterpret_cast<device const bfloat2 *>(x_base + ulong(row) * K + kbase);
        const float2 xa = float2(x2[0]), xb = float2(x2[4]);
        acc0[r] = fma(xa.x, float(v0.x), fma(xa.y, float(v0.y), fma(xb.x, float(v1.x), fma(xb.y, float(v1.y), acc0[r]))));
        acc1[r] = fma(xa.x, float(v2.x), fma(xa.y, float(v2.y), fma(xb.x, float(v3.x), fma(xb.y, float(v3.y), acc1[r]))));
      }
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

// Single-pass decode (splits == 1, rows 1..4): computes [first_row .. first_row + live_rows) for one 128-col output
// block and runs all live rows' H_128 * svh + epilogue in parallel across the 8 simdgroups (1 barrier total).
template <uint Codebook, ushort R>
__attribute__((noinline)) void exl3_linear_decode_rows(device const bfloat *x_rot, uint first_row, uint live_rows,
                                                       uint K, uint out_stride, uint col_offset, uint n_hw,
                                                       uint epilogue, device const uint *trellis,
                                                       device const half *svh, device void *output,
                                                       device const bfloat *residual, threadgroup float *out_buf,
                                                       uint block_idx, uint sg, uint lane) {
  const uint tn = block_idx * 8u + sg;
  const uint col0 = lane >> 2u;
  float acc0[R], acc1[R];
  exl3_strip_gemv<Codebook, R>(x_rot + ulong(first_row) * K, live_rows, K, tn, n_hw, trellis, 0u, K >> 4u,
                               lane, acc0, acc1);
  if ((lane & 3u) == 0u) {
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      if (r >= live_rows) break;
      out_buf[uint(r) * EXL3_OUTPUT_BLOCK + sg * 16u + col0] = acc0[r];
      out_buf[uint(r) * EXL3_OUTPUT_BLOCK + sg * 16u + col0 + 8u] = acc1[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < live_rows) {
    exl3_finish_row_sg(out_buf + sg * EXL3_OUTPUT_BLOCK, svh, output, residual, first_row + sg, out_stride, col_offset,
                       block_idx * EXL3_OUTPUT_BLOCK, epilogue, lane);
  }
}

// Split-K pass 1 (rows 1..4): writes unrotated fp32 partials[split, row, col] for one K slice.
template <uint Codebook, ushort R>
__attribute__((noinline)) void exl3_linear_split_rows(device const bfloat *x_rot, uint live_rows, uint K, uint N,
                                                      uint n_hw, uint split, uint splits, device const uint *trellis,
                                                      device float *partials, uint block_idx, uint sg, uint lane) {
  const uint in_tiles = K >> 4u;
  const uint tk_begin = (split * in_tiles) / splits;
  const uint tk_end = ((split + 1u) * in_tiles) / splits;
  const uint tn = block_idx * 8u + sg;
  const uint col0 = lane >> 2u;
  float acc0[R], acc1[R];
  exl3_strip_gemv<Codebook, R>(x_rot, live_rows, K, tn, n_hw, trellis, tk_begin, tk_end, lane, acc0, acc1);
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

// Direct register-only Apple9 simdgroup_matrix over [tk_begin, tk_end): computes W^T @ X^T with zero TG staging
// and zero K-loop barriers. Permuting the trellis slot index g = fm * 4 + (fn >> 1) aligns each lane's 8 decoded
// weights directly with sgmatrix::mma_acc's A = W^T fragment layout.
template <uint Codebook, ushort RB>
inline void exl3_strip_smat(device const bfloat *x_rot, uint live_rows, uint K, uint tn, uint n_hw,
                            device const uint *trellis, uint tk_begin, uint tk_end, sgmatrix::Lane l,
                            thread float2 (&acc)[RB][2]) {
  const uint rate = kExl3RateDefined ? kExl3Rate : 0u;
  const uint in_tiles = K >> 4u;
  const uint nwords = (rate ? rate : n_hw) >> 1u;
  const uint g = uint(l.fm) * 4u + (uint(l.fn) >> 1u);
  device const bfloat *xr0[RB], *xr1[RB];
#pragma unroll
  for (ushort r = 0; r < RB; ++r) {
    xr0[r] = x_rot + ulong(min(uint(r) * 8u + uint(l.fn), live_rows - 1u)) * K + uint(l.fm);
    xr1[r] = x_rot + ulong(min(uint(r) * 8u + uint(l.fn) + 1u, live_rows - 1u)) * K + uint(l.fm);
    acc[r][0] = float2(0.0f);
    acc[r][1] = float2(0.0f);
  }
  device const uint *tw = trellis + (ulong(tn) * in_tiles + tk_begin) * nwords;
  for (uint tk = tk_begin; tk < tk_end; ++tk, tw += nwords) {
    uint cw[8];
    exl3_lane_codewords_fc(tw, n_hw, rate, g, cw);
    const half2 a00 = exl3_decode2<Codebook>(uint2(cw[0], cw[1]));
    const half2 a01 = exl3_decode2<Codebook>(uint2(cw[2], cw[3]));
    const half2 a10 = exl3_decode2<Codebook>(uint2(cw[4], cw[5]));
    const half2 a11 = exl3_decode2<Codebook>(uint2(cw[6], cw[7]));
    const uint kb = tk * 16u;
#pragma unroll
    for (ushort r = 0; r < RB; ++r) {
      const bfloat2 b0(xr0[r][kb], xr1[r][kb]);
      const bfloat2 b1(xr0[r][kb + 8u], xr1[r][kb + 8u]);
      sgmatrix::mma_acc(acc[r][0], a00, b0);
      sgmatrix::mma_acc(acc[r][1], a10, b0);
      sgmatrix::mma_acc(acc[r][0], a01, b1);
      sgmatrix::mma_acc(acc[r][1], a11, b1);
    }
  }
}

// Single-pass decode (splits == 1, rows 5..8) via direct register-only sgmatrix (1 barrier total).
template <uint Codebook>
__attribute__((noinline)) void exl3_linear_decode_smat(device const bfloat *x_rot, uint first_row, uint live_rows,
                                                       uint K, uint out_stride, uint col_offset, uint n_hw,
                                                       uint epilogue, device const uint *trellis,
                                                       device const half *svh, device void *output,
                                                       device const bfloat *residual, threadgroup float *out_buf,
                                                       uint block_idx, uint sg, uint lane) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[1][2];
  exl3_strip_smat<Codebook, 1>(x_rot + ulong(first_row) * K, live_rows, K, block_idx * 8u + sg, n_hw, trellis, 0u,
                               K >> 4u, l, acc);
  if (uint(l.fn) < live_rows) {
    const uint c = sg * 16u + uint(l.fm);
    out_buf[uint(l.fn) * EXL3_OUTPUT_BLOCK + c] = acc[0][0].x;
    out_buf[uint(l.fn) * EXL3_OUTPUT_BLOCK + c + 8u] = acc[0][1].x;
    if (uint(l.fn) + 1u < live_rows) {
      out_buf[(uint(l.fn) + 1u) * EXL3_OUTPUT_BLOCK + c] = acc[0][0].y;
      out_buf[(uint(l.fn) + 1u) * EXL3_OUTPUT_BLOCK + c + 8u] = acc[0][1].y;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < live_rows) {
    exl3_finish_row_sg(out_buf + sg * EXL3_OUTPUT_BLOCK, svh, output, residual, first_row + sg, out_stride, col_offset,
                       block_idx * EXL3_OUTPUT_BLOCK, epilogue, lane);
  }
}

// Split-K pass 1 (rows 5..8) via direct register-only sgmatrix (zero TG memory, zero barriers).
template <uint Codebook>
__attribute__((noinline)) void exl3_linear_split_smat(device const bfloat *x_rot, uint live_rows, uint K, uint N,
                                                      uint n_hw, uint split, uint splits, device const uint *trellis,
                                                      device float *partials, uint block_idx, uint sg, uint lane) {
  const uint in_tiles = K >> 4u;
  const uint tk_begin = (split * in_tiles) / splits;
  const uint tk_end = ((split + 1u) * in_tiles) / splits;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[1][2];
  exl3_strip_smat<Codebook, 1>(x_rot, live_rows, K, block_idx * 8u + sg, n_hw, trellis, tk_begin, tk_end, l, acc);
  if (uint(l.fn) >= live_rows) return;
  const uint c = block_idx * EXL3_OUTPUT_BLOCK + sg * 16u + uint(l.fm);
  device float *dst_split = partials + ulong(split) * live_rows * N;
  dst_split[ulong(l.fn) * N + c] = acc[0][0].x;
  dst_split[ulong(l.fn) * N + c + 8u] = acc[0][1].x;
  if (uint(l.fn) + 1u < live_rows) {
    dst_split[ulong(l.fn + 1u) * N + c] = acc[0][0].y;
    dst_split[ulong(l.fn + 1u) * N + c + 8u] = acc[0][1].y;
  }
}

// Direct register-only Apple9 simdgroup_matrix prefill over one 128-col output block x (RB * 8) rows.
// Uses only 4 KB TG memory (8x128 float park in epilogue; zero K-loop staging or barriers).
template <uint Codebook, ushort RB>
__attribute__((noinline)) void exl3_linear_prefill_tile(device const bfloat *x_rot, uint first_row, uint live_rows,
                                                        uint K, uint out_stride, uint col_offset, uint n_hw,
                                                        uint epilogue, device const uint *trellis,
                                                        device const half *svh, device void *output,
                                                        device const bfloat *residual, threadgroup float *park,
                                                        uint block_idx, uint sg, uint lane) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[RB][2];
  exl3_strip_smat<Codebook, RB>(x_rot + ulong(first_row) * K, live_rows, K, block_idx * 8u + sg, n_hw, trellis, 0u,
                                K >> 4u, l, acc);
  const uint out_block = block_idx * EXL3_OUTPUT_BLOCK;
#pragma unroll
  for (ushort rb = 0; rb < RB; ++rb) {
    const uint r0 = uint(rb) * 8u;
    if (r0 >= live_rows) break;
    const uint slice = min(8u, live_rows - r0);
    if (uint(l.fn) < slice) {
      const uint c = sg * 16u + uint(l.fm);
      park[uint(l.fn) * EXL3_OUTPUT_BLOCK + c] = acc[rb][0].x;
      park[uint(l.fn) * EXL3_OUTPUT_BLOCK + c + 8u] = acc[rb][1].x;
      if (uint(l.fn) + 1u < slice) {
        park[(uint(l.fn) + 1u) * EXL3_OUTPUT_BLOCK + c] = acc[rb][0].y;
        park[(uint(l.fn) + 1u) * EXL3_OUTPUT_BLOCK + c + 8u] = acc[rb][1].y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < slice) {
      exl3_finish_row_sg(park + sg * EXL3_OUTPUT_BLOCK, svh, output, residual, first_row + r0 + sg, out_stride,
                         col_offset, out_block, epilogue, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
  threadgroup float out_buf[8 * EXL3_OUTPUT_BLOCK];
  const uint first_row = group.y * 8u;
  if (first_row >= p.rows) return;
  const uint live = min(8u, p.rows - first_row);
  if (live == 1u)
    exl3_linear_decode_rows<Codebook, 1>(x_rot, first_row, live, p.input_size, p.out_stride, p.col_offset,
                                         p.n_halfwords, p.epilogue, trellis, svh, output, residual, out_buf, group.x,
                                         simd_group, simd_lane);
  else if (live == 2u)
    exl3_linear_decode_rows<Codebook, 2>(x_rot, first_row, live, p.input_size, p.out_stride, p.col_offset,
                                         p.n_halfwords, p.epilogue, trellis, svh, output, residual, out_buf, group.x,
                                         simd_group, simd_lane);
  else if (live <= 4u)
    exl3_linear_decode_rows<Codebook, 4>(x_rot, first_row, live, p.input_size, p.out_stride, p.col_offset,
                                         p.n_halfwords, p.epilogue, trellis, svh, output, residual, out_buf, group.x,
                                         simd_group, simd_lane);
  else
    exl3_linear_decode_smat<Codebook>(x_rot, first_row, live, p.input_size, p.out_stride, p.col_offset, p.n_halfwords,
                                      p.epilogue, trellis, svh, output, residual, out_buf, group.x, simd_group,
                                      simd_lane);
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
    exl3_linear_split_smat<Codebook>(x_rot, p.rows, p.input_size, p.output_size, p.n_halfwords, group.y, p.splits,
                                     trellis, partials, group.x, simd_group, simd_lane);
}

// Split-K pass 2: reduces partials[0..splits-1], applies zero-barrier single-simdgroup H_128 * svh + epilogue.
// Grid: (N / 128, rows, 1), TG: (32, 1, 1).
kernel void exl3_linear_finish(device const float *partials [[buffer(0)]], device const half *svh [[buffer(1)]],
                               device void *output [[buffer(2)]], device const bfloat *residual [[buffer(3)]],
                               constant Exl3LinearParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.y;
  const uint col = group.x * EXL3_OUTPUT_BLOCK + lane;
  const ulong stride = ulong(p.rows) * p.output_size;
  const ulong base = ulong(row) * p.output_size + col;
  float4 sum(0.0f);
  for (uint s = 0u; s < p.splits; ++s) {
    const ulong at = ulong(s) * stride + base;
    sum += float4(partials[at], partials[at + 32u], partials[at + 64u], partials[at + 96u]);
  }
  const float4 v = hadamard4(hadamard32(sum, lane)) * kExl3Had128Scale;
  const ulong dst = ulong(row) * p.out_stride + p.col_offset + col;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    exl3_store_elem(output, residual, dst + j * 32u, v[j] * float(svh[col + j * 32u]), p.epilogue);
  }
}

// Prefill kernel (rows > 8). Grid: (N / 128, ceil(rows / 32), 1), TG: (256, 1, 1).
template <uint Codebook>
kernel void exl3_linear_prefill(device const bfloat *x_rot [[buffer(0)]], device const uint *trellis [[buffer(1)]],
                                device const half *svh [[buffer(2)]], device void *output [[buffer(3)]],
                                device const bfloat *residual [[buffer(4)]], constant Exl3LinearParams &p [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float park[8 * EXL3_OUTPUT_BLOCK];
  const uint first_row = group.y * EXL3_PREFILL_ROWS;
  if (first_row >= p.rows) return;
  const uint live = min(EXL3_PREFILL_ROWS, p.rows - first_row);
  if (live <= 8u)
    exl3_linear_prefill_tile<Codebook, 1>(x_rot, first_row, live, p.input_size, p.out_stride, p.col_offset,
                                          p.n_halfwords, p.epilogue, trellis, svh, output, residual, park, group.x,
                                          simd_group, simd_lane);
  else if (live <= 16u)
    exl3_linear_prefill_tile<Codebook, 2>(x_rot, first_row, live, p.input_size, p.out_stride, p.col_offset,
                                          p.n_halfwords, p.epilogue, trellis, svh, output, residual, park, group.x,
                                          simd_group, simd_lane);
  else if (live <= 24u)
    exl3_linear_prefill_tile<Codebook, 3>(x_rot, first_row, live, p.input_size, p.out_stride, p.col_offset,
                                          p.n_halfwords, p.epilogue, trellis, svh, output, residual, park, group.x,
                                          simd_group, simd_lane);
  else
    exl3_linear_prefill_tile<Codebook, 4>(x_rot, first_row, live, p.input_size, p.out_stride, p.col_offset,
                                          p.n_halfwords, p.epilogue, trellis, svh, output, residual, park, group.x,
                                          simd_group, simd_lane);
}

#define EXL3_LINEAR_KERNELS(Cb, Name)                                                                                  \
  template [[host_name("exl3_linear_decode_" #Name)]] kernel decltype(exl3_linear_decode<Cb>) exl3_linear_decode<Cb>;  \
  template [[host_name("exl3_linear_split_" #Name)]] kernel decltype(exl3_linear_split<Cb>) exl3_linear_split<Cb>;     \
  template [[host_name("exl3_linear_prefill_" #Name)]] kernel decltype(exl3_linear_prefill<Cb>)                        \
      exl3_linear_prefill<Cb>;

EXL3_LINEAR_KERNELS(Exl3Mul1, mul1)
EXL3_LINEAR_KERNELS(Exl3Mcg, mcg)
#undef EXL3_LINEAR_KERNELS
