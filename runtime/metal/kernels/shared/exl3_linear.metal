// EXL3 dense linear kernels: block-128 input rotation, 128-thread dual-tile register GEMV (rows 1..4) and
// register-only Apple9 simdgroup_matrix (rows 5..32), with single-dispatch atomic split-K reduction.
#pragma clang fp reassociate(off)
#include "metal/abi/Exl3.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/exl3.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"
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

// Last-arriving threadgroup reduces fp32 partials across all K splits, applies H_128 * svh + epilogue, and resets counter.
inline void exl3_finish_split_block(device coherent(device) const float *partials, device const half *svh,
                                    device void *output, device const bfloat *residual, device atomic_uint *counter,
                                    uint live_rows, uint output_size, uint out_stride, uint col_offset, uint block_idx,
                                    uint splits, uint epilogue, uint sg, uint lane, uint tid,
                                    threadgroup uint *arrival) {
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  const uint out_block = block_idx * EXL3_OUTPUT_BLOCK;
  const uint col = out_block + lane;
  const ulong split_stride = ulong(live_rows) * output_size;
  for (uint r = sg; r < live_rows; r += 4u) {
    const ulong base = ulong(r) * output_size + col;
    float4 sum(0.0f);
    for (uint s = 0u; s < splits; ++s) {
      const ulong at = ulong(s) * split_stride + base;
      sum += float4(partials[at], partials[at + 32u], partials[at + 64u], partials[at + 96u]);
    }
    const float4 v = hadamard4(hadamard32(sum, lane)) * kExl3Had128Scale;
    const ulong dst = ulong(r) * out_stride + col_offset + col;
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      exl3_store_elem(output, residual, dst + j * 32u, v[j] * float(svh[col + j * 32u]), epilogue);
    }
  }
  split_release(counter, tid);
}

// Dual-tile (32 cols/sg) register GEMV over [tk_begin, tk_end) for rows 1..4: issues both tiles' loads before decode
// and reuses loaded inputs across both adjacent 16-col tiles.
template <uint Codebook, ushort R>
inline void exl3_pair_gemv(device const bfloat *x_rot, uint live_rows, uint K, uint tn0, uint n_hw,
                           device const uint *trellis, uint tk_begin, uint tk_end, uint lane,
                           thread float (&acc)[R][4]) {
  const uint rate = kExl3RateDefined ? kExl3Rate : 0u;
  const uint in_tiles = K >> 4u;
  const uint nwords = (rate ? rate : n_hw) >> 1u;
  const ulong strip_stride = ulong(in_tiles) * nwords;
  device const uint *tw0 = trellis + (ulong(tn0) * in_tiles + tk_begin) * nwords;
  device const uint *tw1 = tw0 + strip_stride;
  device const bfloat *x_base = x_rot + (lane & 3u) * 2u;
  float sumx[R];
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    acc[r][0] = 0.0f;
    acc[r][1] = 0.0f;
    acc[r][2] = 0.0f;
    acc[r][3] = 0.0f;
    sumx[r] = 0.0f;
  }
  for (uint tk = tk_begin; tk < tk_end; ++tk, tw0 += nwords, tw1 += nwords) {
    uint cw0[8], cw1[8];
    exl3_lane_codewords_fc(tw0, n_hw, rate, lane, cw0);
    exl3_lane_codewords_fc(tw1, n_hw, rate, lane, cw1);
    const uint kbase = tk * 16u;
    float2 xa[R], xb[R];
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      const uint row = (R == 1) ? 0u : min(uint(r), live_rows - 1u);
      device const bfloat2 *x2 = reinterpret_cast<device const bfloat2 *>(x_base + ulong(row) * K + kbase);
      xa[r] = float2(x2[0]);
      xb[r] = float2(x2[4]);
      if constexpr (Codebook == Exl3Mul1) sumx[r] += (xa[r].x + xa[r].y) + (xb[r].x + xb[r].y);
    }
    const auto dec = [](uint2 cw) {
      if constexpr (Codebook == Exl3Mul1) return exl3_decode_mul1_raw_2(cw);
      else return exl3_decode_mcg_2(cw);
    };
    const half2 v0 = dec(uint2(cw0[0], cw0[1]));
    const half2 v1 = dec(uint2(cw0[2], cw0[3]));
    const half2 v2 = dec(uint2(cw0[4], cw0[5]));
    const half2 v3 = dec(uint2(cw0[6], cw0[7]));
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      acc[r][0] =
          fma(xa[r].x, float(v0.x), fma(xa[r].y, float(v0.y), fma(xb[r].x, float(v1.x), fma(xb[r].y, float(v1.y), acc[r][0]))));
      acc[r][1] =
          fma(xa[r].x, float(v2.x), fma(xa[r].y, float(v2.y), fma(xb[r].x, float(v3.x), fma(xb[r].y, float(v3.y), acc[r][1]))));
    }
    const half2 w0 = dec(uint2(cw1[0], cw1[1]));
    const half2 w1 = dec(uint2(cw1[2], cw1[3]));
    const half2 w2 = dec(uint2(cw1[4], cw1[5]));
    const half2 w3 = dec(uint2(cw1[6], cw1[7]));
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      acc[r][2] =
          fma(xa[r].x, float(w0.x), fma(xa[r].y, float(w0.y), fma(xb[r].x, float(w1.x), fma(xb[r].y, float(w1.y), acc[r][2]))));
      acc[r][3] =
          fma(xa[r].x, float(w2.x), fma(xa[r].y, float(w2.y), fma(xb[r].x, float(w3.x), fma(xb[r].y, float(w3.y), acc[r][3]))));
    }
  }
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
#pragma unroll
    for (ushort t = 0; t < 4; ++t) {
      if constexpr (Codebook == Exl3Mul1) acc[r][t] = fma(acc[r][t], kExl3Mul1Alpha, sumx[r] * kExl3Mul1Beta);
      acc[r][t] += simd_shuffle_xor(acc[r][t], 1u);
      acc[r][t] += simd_shuffle_xor(acc[r][t], 2u);
    }
  }
}

// Single-dispatch decode (splits >= 1, rows 1..4) via 128-thread dual-tile GEMV + atomic split-K reduction.
template <uint Codebook, ushort R>
__attribute__((noinline)) void exl3_linear_decode_rows(device const bfloat *x_rot, uint live_rows, uint K, uint N,
                                                       uint out_stride, uint col_offset, uint n_hw, uint split,
                                                       uint splits, uint epilogue, device const uint *trellis,
                                                       device const half *svh, device void *output,
                                                       device const bfloat *residual,
                                                       device coherent(device) float *partials,
                                                       device atomic_uint *counters, threadgroup float *out_buf,
                                                       threadgroup uint *arrival, uint block_idx, uint sg, uint lane,
                                                       uint tid) {
  const uint in_tiles = K >> 4u;
  const uint tk_begin = (split * in_tiles) / splits;
  const uint tk_end = ((split + 1u) * in_tiles) / splits;
  const uint col0 = lane >> 2u;
  float acc[R][4];
  exl3_pair_gemv<Codebook, R>(x_rot, live_rows, K, block_idx * 8u + sg * 2u, n_hw, trellis, tk_begin, tk_end, lane,
                              acc);
  if (splits == 1u) {
    if ((lane & 3u) == 0u) {
#pragma unroll
      for (ushort r = 0; r < R; ++r) {
        if (r >= live_rows) break;
        const uint dst = uint(r) * EXL3_OUTPUT_BLOCK + sg * 32u + col0;
        out_buf[dst + 0u] = acc[r][0];
        out_buf[dst + 8u] = acc[r][1];
        out_buf[dst + 16u] = acc[r][2];
        out_buf[dst + 24u] = acc[r][3];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < live_rows) {
      exl3_finish_row_sg(out_buf + sg * EXL3_OUTPUT_BLOCK, svh, output, residual, sg, out_stride, col_offset,
                         block_idx * EXL3_OUTPUT_BLOCK, epilogue, lane);
    }
    return;
  }
  if ((lane & 3u) == 0u) {
    const uint base_col = block_idx * EXL3_OUTPUT_BLOCK + sg * 32u + col0;
    device coherent(device) float *dst_split = partials + ulong(split) * live_rows * N;
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      if (r >= live_rows) break;
      const ulong dst = ulong(r) * N + base_col;
      dst_split[dst + 0u] = acc[r][0];
      dst_split[dst + 8u] = acc[r][1];
      dst_split[dst + 16u] = acc[r][2];
      dst_split[dst + 24u] = acc[r][3];
    }
  }
  exl3_finish_split_block(partials, svh, output, residual, counters + block_idx, live_rows, N, out_stride, col_offset,
                          block_idx, splits, epilogue, sg, lane, tid, arrival);
}

// Direct register-only Apple9 simdgroup_matrix over [tk_begin, tk_end) for 2 adjacent 16-col output tiles (32 cols)
// per simdgroup: issues both tiles' L1-cached loads before decode/MMA, reuses loaded input pairs across both tiles,
// and executes native homogeneous half x half -> float MMA.
template <uint Codebook, ushort RB>
inline void exl3_pair_smat(device const bfloat *x_rot, uint live_rows, uint K, uint tn0, uint n_hw,
                           device const uint *trellis, uint tk_begin, uint tk_end, sgmatrix::Lane l,
                           thread float2 (&acc)[RB][4]) {
  const uint rate = kExl3RateDefined ? kExl3Rate : 0u;
  const uint in_tiles = K >> 4u;
  const uint nwords = (rate ? rate : n_hw) >> 1u;
  const uint g = uint(l.fm) * 4u + (uint(l.fn) >> 1u);
  device const bfloat *xr0[RB], *xr1[RB];
  float2 sumx[RB];
#pragma unroll
  for (ushort r = 0; r < RB; ++r) {
    xr0[r] = x_rot + ulong(min(uint(r) * 8u + uint(l.fn), live_rows - 1u)) * K + uint(l.fm);
    xr1[r] = x_rot + ulong(min(uint(r) * 8u + uint(l.fn) + 1u, live_rows - 1u)) * K + uint(l.fm);
    sumx[r] = float2(0.0f);
#pragma unroll
    for (ushort t = 0; t < 4; ++t) acc[r][t] = float2(0.0f);
  }
  const ulong strip_stride = ulong(in_tiles) * nwords;
  device const uint *tw0 = trellis + (ulong(tn0) * in_tiles + tk_begin) * nwords;
  device const uint *tw1 = tw0 + strip_stride;
  const auto dec = [](uint2 cw) {
    if constexpr (Codebook == Exl3Mul1) return exl3_decode_mul1_raw_2(cw);
    else return exl3_decode_mcg_2(cw);
  };
  for (uint tk = tk_begin; tk < tk_end; ++tk, tw0 += nwords, tw1 += nwords) {
    uint cw0[8], cw1[8];
    exl3_lane_codewords_fc(tw0, n_hw, rate, g, cw0);
    exl3_lane_codewords_fc(tw1, n_hw, rate, g, cw1);
    const uint kb = tk * 16u;
    half2 b0[RB], b1[RB];
#pragma unroll
    for (ushort r = 0; r < RB; ++r) {
      b0[r] = half2(half(xr0[r][kb]), half(xr1[r][kb]));
      b1[r] = half2(half(xr0[r][kb + 8u]), half(xr1[r][kb + 8u]));
      if constexpr (Codebook == Exl3Mul1) sumx[r] += float2(b0[r]) + float2(b1[r]);
    }
    const half2 a00 = dec(uint2(cw0[0], cw0[1]));
    const half2 a01 = dec(uint2(cw0[2], cw0[3]));
    const half2 a10 = dec(uint2(cw0[4], cw0[5]));
    const half2 a11 = dec(uint2(cw0[6], cw0[7]));
#pragma unroll
    for (ushort r = 0; r < RB; ++r) {
      sgmatrix::mma_acc(acc[r][0], a00, b0[r]);
      sgmatrix::mma_acc(acc[r][1], a10, b0[r]);
      sgmatrix::mma_acc(acc[r][0], a01, b1[r]);
      sgmatrix::mma_acc(acc[r][1], a11, b1[r]);
    }
    const half2 c00 = dec(uint2(cw1[0], cw1[1]));
    const half2 c01 = dec(uint2(cw1[2], cw1[3]));
    const half2 c10 = dec(uint2(cw1[4], cw1[5]));
    const half2 c11 = dec(uint2(cw1[6], cw1[7]));
#pragma unroll
    for (ushort r = 0; r < RB; ++r) {
      sgmatrix::mma_acc(acc[r][2], c00, b0[r]);
      sgmatrix::mma_acc(acc[r][3], c10, b0[r]);
      sgmatrix::mma_acc(acc[r][2], c01, b1[r]);
      sgmatrix::mma_acc(acc[r][3], c11, b1[r]);
    }
  }
  if constexpr (Codebook == Exl3Mul1) {
#pragma unroll
    for (ushort r = 0; r < RB; ++r) {
      sumx[r] += simd_shuffle_xor(sumx[r], 2u);
      sumx[r] += simd_shuffle_xor(sumx[r], 4u);
      sumx[r] += simd_shuffle_xor(sumx[r], 16u);
      const float2 bias = sumx[r] * kExl3Mul1Beta;
#pragma unroll
      for (ushort t = 0; t < 4; ++t) acc[r][t] = fma(acc[r][t], kExl3Mul1Alpha, bias);
    }
  }
}

// 128-thread register-only Apple9 simdgroup_matrix prefill over one 128-col output block x (RB * 8) rows.
template <uint Codebook, ushort RB>
__attribute__((noinline)) void exl3_linear_prefill_tile(device const bfloat *x_rot, uint first_row, uint live_rows,
                                                        uint K, uint out_stride, uint col_offset, uint n_hw,
                                                        uint epilogue, device const uint *trellis,
                                                        device const half *svh, device void *output,
                                                        device const bfloat *residual, threadgroup float *park,
                                                        uint block_idx, uint sg, uint lane) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[RB][4];
  exl3_pair_smat<Codebook, RB>(x_rot + ulong(first_row) * K, live_rows, K, block_idx * 8u + sg * 2u, n_hw, trellis, 0u,
                               K >> 4u, l, acc);
  const uint out_block = block_idx * EXL3_OUTPUT_BLOCK;
#pragma unroll
  for (ushort rb = 0; rb < RB; ++rb) {
    const uint r0 = uint(rb) * 8u;
    if (r0 >= live_rows) break;
    const uint slice = min(8u, live_rows - r0);
    if (uint(l.fn) < slice) {
      const uint c = sg * 32u + uint(l.fm);
      const uint p0 = uint(l.fn) * EXL3_OUTPUT_BLOCK + c;
      park[p0 + 0u] = acc[rb][0].x;
      park[p0 + 8u] = acc[rb][1].x;
      park[p0 + 16u] = acc[rb][2].x;
      park[p0 + 24u] = acc[rb][3].x;
      if (uint(l.fn) + 1u < slice) {
        const uint p1 = (uint(l.fn) + 1u) * EXL3_OUTPUT_BLOCK + c;
        park[p1 + 0u] = acc[rb][0].y;
        park[p1 + 8u] = acc[rb][1].y;
        park[p1 + 16u] = acc[rb][2].y;
        park[p1 + 24u] = acc[rb][3].y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < slice; r += 4u) {
      exl3_finish_row_sg(park + r * EXL3_OUTPUT_BLOCK, svh, output, residual, first_row + r0 + r, out_stride,
                         col_offset, out_block, epilogue, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

} // namespace

// Decode kernel for rows 1..4 (splits >= 1, single-dispatch atomic split-K). Grid: (N / 128, splits, 1), TG: (128, 1, 1).
template <uint Codebook>
kernel void exl3_linear_decode(device const bfloat *x_rot [[buffer(0)]], device const uint *trellis [[buffer(1)]],
                               device const half *svh [[buffer(2)]], device void *output [[buffer(3)]],
                               device const bfloat *residual [[buffer(4)]],
                               device coherent(device) float *partials [[buffer(5)]],
                               device atomic_uint *counters [[buffer(6)]], constant Exl3LinearParams &p [[buffer(7)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float out_buf[4 * EXL3_OUTPUT_BLOCK];
  threadgroup uint arrival;
  if (p.rows == 1u)
    exl3_linear_decode_rows<Codebook, 1>(x_rot, p.rows, p.input_size, p.output_size, p.out_stride, p.col_offset,
                                         p.n_halfwords, group.y, p.splits, p.epilogue, trellis, svh, output, residual,
                                         partials, counters, out_buf, &arrival, group.x, simd_group, simd_lane, tid);
  else if (p.rows == 2u)
    exl3_linear_decode_rows<Codebook, 2>(x_rot, p.rows, p.input_size, p.output_size, p.out_stride, p.col_offset,
                                         p.n_halfwords, group.y, p.splits, p.epilogue, trellis, svh, output, residual,
                                         partials, counters, out_buf, &arrival, group.x, simd_group, simd_lane, tid);
  else
    exl3_linear_decode_rows<Codebook, 4>(x_rot, p.rows, p.input_size, p.output_size, p.out_stride, p.col_offset,
                                         p.n_halfwords, group.y, p.splits, p.epilogue, trellis, svh, output, residual,
                                         partials, counters, out_buf, &arrival, group.x, simd_group, simd_lane, tid);
}

// Decode kernel for rows 5..8 (splits >= 1, single-dispatch atomic split-K). Grid: (N / 128, splits, 1), TG: (128, 1, 1).
template <uint Codebook>
kernel void exl3_linear_decode_smat_k(device const bfloat *x_rot [[buffer(0)]],
                                      device const uint *trellis [[buffer(1)]], device const half *svh [[buffer(2)]],
                                      device void *output [[buffer(3)]], device const bfloat *residual [[buffer(4)]],
                                      device coherent(device) float *partials [[buffer(5)]],
                                      device atomic_uint *counters [[buffer(6)]],
                                      constant Exl3LinearParams &p [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd_lane [[thread_index_in_simdgroup]],
                                      uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float out_buf[8 * EXL3_OUTPUT_BLOCK];
  threadgroup uint arrival;
  const uint in_tiles = p.input_size >> 4u;
  const uint tk_begin = (group.y * in_tiles) / p.splits;
  const uint tk_end = ((group.y + 1u) * in_tiles) / p.splits;
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  float2 acc[1][4];
  exl3_pair_smat<Codebook, 1>(x_rot, p.rows, p.input_size, group.x * 8u + simd_group * 2u, p.n_halfwords, trellis,
                              tk_begin, tk_end, l, acc);
  if (p.splits == 1u) {
    if (uint(l.fn) < p.rows) {
      const uint c = simd_group * 32u + uint(l.fm);
      const uint r0 = uint(l.fn) * EXL3_OUTPUT_BLOCK + c;
      out_buf[r0 + 0u] = acc[0][0].x;
      out_buf[r0 + 8u] = acc[0][1].x;
      out_buf[r0 + 16u] = acc[0][2].x;
      out_buf[r0 + 24u] = acc[0][3].x;
      if (uint(l.fn) + 1u < p.rows) {
        const uint r1 = (uint(l.fn) + 1u) * EXL3_OUTPUT_BLOCK + c;
        out_buf[r1 + 0u] = acc[0][0].y;
        out_buf[r1 + 8u] = acc[0][1].y;
        out_buf[r1 + 16u] = acc[0][2].y;
        out_buf[r1 + 24u] = acc[0][3].y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = simd_group; r < p.rows; r += 4u) {
      exl3_finish_row_sg(out_buf + r * EXL3_OUTPUT_BLOCK, svh, output, residual, r, p.out_stride, p.col_offset,
                         group.x * EXL3_OUTPUT_BLOCK, p.epilogue, simd_lane);
    }
    return;
  }
  if (uint(l.fn) < p.rows) {
    const uint c = group.x * EXL3_OUTPUT_BLOCK + simd_group * 32u + uint(l.fm);
    device coherent(device) float *dst_split = partials + ulong(group.y) * p.rows * p.output_size;
    const ulong r0 = ulong(l.fn) * p.output_size + c;
    dst_split[r0 + 0u] = acc[0][0].x;
    dst_split[r0 + 8u] = acc[0][1].x;
    dst_split[r0 + 16u] = acc[0][2].x;
    dst_split[r0 + 24u] = acc[0][3].x;
    if (uint(l.fn) + 1u < p.rows) {
      const ulong r1 = ulong(l.fn + 1u) * p.output_size + c;
      dst_split[r1 + 0u] = acc[0][0].y;
      dst_split[r1 + 8u] = acc[0][1].y;
      dst_split[r1 + 16u] = acc[0][2].y;
      dst_split[r1 + 24u] = acc[0][3].y;
    }
  }
  exl3_finish_split_block(partials, svh, output, residual, counters + group.x, p.rows, p.output_size, p.out_stride,
                          p.col_offset, group.x, p.splits, p.epilogue, simd_group, simd_lane, tid, &arrival);
}

// Prefill kernel (rows > 8). Grid: (N / 128, ceil(rows / 32), 1), TG: (128, 1, 1).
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
  template [[host_name("exl3_linear_decode_smat_" #Name)]] kernel decltype(exl3_linear_decode_smat_k<Cb>)              \
      exl3_linear_decode_smat_k<Cb>;                                                                                   \
  template [[host_name("exl3_linear_prefill_" #Name)]] kernel decltype(exl3_linear_prefill<Cb>)                        \
      exl3_linear_prefill<Cb>;

EXL3_LINEAR_KERNELS(Exl3Mul1, mul1)
EXL3_LINEAR_KERNELS(Exl3Mcg, mcg)
#undef EXL3_LINEAR_KERNELS
