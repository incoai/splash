// EXL3 routed MoE kernels (ungated ClampedSquare MoE, e.g. NemoChonk-Nano-95B-A7B-Preview-exl3).
// Expert chunk layout per projection z (1 = up/w1, 2 = down/w2):
//   c.w0   : trellis [N/16, K/16, n/2] uint32 per slot (output-tile-major, repacked by moe_exl3_load)
//   c.w1   : suh     [K] fp16 input signs per slot
//   c.meta : svh     [N] fp16 output signs/scales per slot
// The up pass fuses H_128(z) * svh1 -> ClampedSquare -> * suh2 -> H_128 into one register-only simdgroup epilogue.
#pragma clang fp reassociate(off)
#include "metal/abi/Exl3.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/exl3.h"
#include "metal/kernels/common/moe_expert_chunk.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/sgmatrix.h"
#include <metal_stdlib>

using namespace metal;

constant uint kExl3Rate [[function_constant(EXL3_CONSTANT_RATE)]];
constant bool kExl3RateDefined = is_function_constant_defined(kExl3Rate);

// Fused MoE row gather + per-expert block-128 Hadamard input rotation for w1 (projection 1's c.w1 = suh1).
// Zero-barrier single-simdgroup WHT. Grid: (max_tiles, K / 128, 1), TG: (32, 1, 1).
kernel void moe_exl3_gather_rotate_in(device const bfloat *input [[buffer(0)]],
                                      device const uint *grouped_routes [[buffer(1)]],
                                      device const MoeTileDescriptor *tiles [[buffer(2)]],
                                      device const uint *tile_count [[buffer(3)]],
                                      device const uint *slots [[buffer(4)]],
                                      device bfloat *grouped_input [[buffer(5)]],
                                      constant Exl3MoeRotateParams &p [[buffer(6)]],
                                      constant ulong *chunks [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.x;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[tile.expert], 1u);
  const uint col = group.y * EXL3_HAD_DIM + lane;
  device const half *suh = reinterpret_cast<device const half *>(c.w1) + ulong(c.local) * p.width + col;
  const float4 sign = float4(float(suh[0u]), float(suh[32u]), float(suh[64u]), float(suh[96u]));
  for (uint r = 0u; r < tile.rows; ++r) {
    const uint dst_row = tile.first_row + r;
    const uint src_row = grouped_routes[dst_row] / p.routes_per_row;
    const ulong src = ulong(src_row) * p.width + col;
    const ulong dst = ulong(dst_row) * p.width + col;
    float4 v = float4(float(input[src]), float(input[src + 32u]), float(input[src + 64u]), float(input[src + 96u])) * sign;
    v = hadamard4(hadamard32(v, lane)) * kExl3Had128Scale;
    grouped_input[dst] = bfloat(v.x);
    grouped_input[dst + 32u] = bfloat(v.y);
    grouped_input[dst + 64u] = bfloat(v.z);
    grouped_input[dst + 96u] = bfloat(v.w);
  }
}

namespace {

// Single-simdgroup 128-point WHT + svh (+ fused ClampedSquare -> * suh_down -> WHT for up pass), zero barriers.
template <bool FuseDownRot>
inline void exl3_moe_finish_row_sg(threadgroup const float *row_buf, device const half *svh,
                                   device const half *suh_down, device bfloat *output, uint dst_row, uint N,
                                   uint out_block, uint lane) {
  float4 v(row_buf[lane], row_buf[32u + lane], row_buf[64u + lane], row_buf[96u + lane]);
  v = hadamard4(hadamard32(v, lane)) * kExl3Had128Scale;
  v *= float4(float(svh[out_block + lane]), float(svh[out_block + 32u + lane]),
              float(svh[out_block + 64u + lane]), float(svh[out_block + 96u + lane]));
  if constexpr (FuseDownRot) {
    v = float4(float(bfloat(ClampedSquare::value(v.x))) * float(suh_down[out_block + lane]),
               float(bfloat(ClampedSquare::value(v.y))) * float(suh_down[out_block + 32u + lane]),
               float(bfloat(ClampedSquare::value(v.z))) * float(suh_down[out_block + 64u + lane]),
               float(bfloat(ClampedSquare::value(v.w))) * float(suh_down[out_block + 96u + lane]));
    v = hadamard4(hadamard32(v, lane)) * kExl3Had128Scale;
  }
  const ulong base = ulong(dst_row) * N + out_block + lane;
  output[base + 0u] = bfloat(v.x);
  output[base + 32u] = bfloat(v.y);
  output[base + 64u] = bfloat(v.z);
  output[base + 96u] = bfloat(v.w);
}

template <uint Codebook, ushort R>
inline void exl3_moe_strip_gemv(device const bfloat *x, uint live_rows, uint K, uint tn, uint n_hw,
                                device const uint *trellis, uint lane, uint tk_begin, uint tk_end,
                                thread float (&acc0)[R], thread float (&acc1)[R]) {
  const uint rate = kExl3RateDefined ? kExl3Rate : 0u;
  const uint in_tiles = K >> 4u;
  const uint nwords = (rate ? rate : n_hw) >> 1u;
  device const uint *tw = trellis + (ulong(tn) * in_tiles + tk_begin) * nwords;
  device const bfloat *x_base = x + (lane & 3u) * 2u;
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

// Register GEMV for MoE up (FuseDownRot = true) or down (FuseDownRot = false), 1 barrier total.
template <uint Codebook, ushort R, bool FuseDownRot>
__attribute__((noinline)) void exl3_moe_gemv(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                             uint n_hw, device const uint *trellis, device const half *svh,
                                             device const half *suh_down, device bfloat *output,
                                             threadgroup float *out_buf, uint block_idx, uint sg, uint lane) {
  const uint tn = block_idx * 8u + sg;
  const uint col0 = lane >> 2u;
  float acc0[R], acc1[R];
  exl3_moe_strip_gemv<Codebook, R>(x, live_rows, K, tn, n_hw, trellis, lane, 0u, K >> 4u, acc0, acc1);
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
    exl3_moe_finish_row_sg<FuseDownRot>(out_buf + sg * EXL3_OUTPUT_BLOCK, svh, suh_down, output, first_row + sg, N,
                                        block_idx * EXL3_OUTPUT_BLOCK, lane);
  }
}

// Register-only split-K MoE down pass (zero TG memory, zero barriers): writes fp32 partials at [splits, routes, N].
template <uint Codebook, ushort R>
__attribute__((noinline)) void exl3_moe_down_split_rows(device const bfloat *x, uint live_rows, uint first_row, uint K,
                                                        uint N, uint n_hw, device const uint *trellis,
                                                        device float *partials, uint block_idx, uint split, uint splits,
                                                        uint routes, uint sg, uint lane) {
  const uint in_tiles = K >> 4u;
  const uint tk_begin = (in_tiles * split) / splits;
  const uint tk_end = (in_tiles * (split + 1u)) / splits;
  const uint tn = block_idx * 8u + sg;
  const uint col0 = lane >> 2u;
  float acc0[R], acc1[R];
  exl3_moe_strip_gemv<Codebook, R>(x, live_rows, K, tn, n_hw, trellis, lane, tk_begin, tk_end, acc0, acc1);
  if ((lane & 3u) == 0u) {
    const uint col = block_idx * EXL3_OUTPUT_BLOCK + sg * 16u + col0;
    const ulong plane_off = ulong(split) * routes;
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      if (r >= live_rows) break;
      const ulong dst = (plane_off + first_row + r) * N + col;
      partials[dst] = acc0[r];
      partials[dst + 8u] = acc1[r];
    }
  }
}

// Direct register-only Apple9 simdgroup_matrix MoE pass for 5..32 rows (4 KB TG park, zero K-loop staging/barriers).
template <uint Codebook, ushort RB, bool FuseDownRot>
__attribute__((noinline)) void exl3_moe_sgmatrix(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                                 uint n_hw, device const uint *trellis, device const half *svh,
                                                 device const half *suh_down, device bfloat *output,
                                                 threadgroup float *park, uint block_idx, uint sg, uint lane) {
  const uint rate = kExl3RateDefined ? kExl3Rate : 0u;
  const uint in_tiles = K >> 4u;
  const uint tn = block_idx * 8u + sg;
  const uint nwords = (rate ? rate : n_hw) >> 1u;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint g = uint(l.fm) * 4u + (uint(l.fn) >> 1u);

  device const bfloat *xr0[RB], *xr1[RB];
  float2 acc[RB][2];
#pragma unroll
  for (ushort r = 0; r < RB; ++r) {
    xr0[r] = x + ulong(min(uint(r) * 8u + uint(l.fn), live_rows - 1u)) * K + uint(l.fm);
    xr1[r] = x + ulong(min(uint(r) * 8u + uint(l.fn) + 1u, live_rows - 1u)) * K + uint(l.fm);
    acc[r][0] = float2(0.0f);
    acc[r][1] = float2(0.0f);
  }

  device const uint *tw = trellis + ulong(tn) * in_tiles * nwords;
  for (uint tk = 0u; tk < in_tiles; ++tk, tw += nwords) {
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
      exl3_moe_finish_row_sg<FuseDownRot>(park + sg * EXL3_OUTPUT_BLOCK, svh, suh_down, output, first_row + r0 + sg, N,
                                          out_block, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct Exl3ExpertView {
  device const uint *trellis;
  device const half *svh;
  device const half *suh_down;
};

template <uint Projection>
inline Exl3ExpertView exl3_expert_view(uint expert, uint K, uint N, uint n_hw, device const uint *slots,
                                       constant ulong *chunks, uint floor_slots, uint chunk_slots) {
  const uint slot = slots[expert];
  const MoeExpertChunk c = moe_expert_chunk(chunks, floor_slots, chunk_slots, slot, Projection);
  const ulong tile_words = ulong(K >> 4u) * ulong(N >> 4u) * ulong(n_hw >> 1u);
  device const uint *trel = reinterpret_cast<device const uint *>(c.w0) + ulong(c.local) * tile_words;
  device const half *svh = reinterpret_cast<device const half *>(c.meta) + ulong(c.local) * N;
  device const half *suh_dn = svh;
  if constexpr (Projection == 1u) {
    const MoeExpertChunk c2 = moe_expert_chunk(chunks, floor_slots, chunk_slots, slot, 2u);
    suh_dn = reinterpret_cast<device const half *>(c2.w1) + ulong(c2.local) * N;
  }
  return {trel, svh, suh_dn};
}

} // namespace

// Capped at R <= 4 (2 KB TG memory, half the static register ceiling of R=8) because >90% of MoE decode tiles have
// 1..2 rows; rare 5..8-row tiles run two 4-row passes.
template <uint Codebook, uint Projection>
kernel void moe_exl3_m8(device const bfloat *input [[buffer(0)]],
                        device const MoeTileDescriptor *tiles [[buffer(1)]],
                        device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                        device const uint *slots [[buffer(4)]], constant Exl3MoePassParams &p [[buffer(5)]],
                        constant ulong *chunks [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                        uint simd_lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float out_buf[4 * EXL3_OUTPUT_BLOCK];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const Exl3ExpertView v = exl3_expert_view<Projection>(tile.expert, p.input_size, p.output_size, p.n_halfwords, slots,
                                                        chunks, p.floor_slots, p.chunk_slots);
  constexpr bool kFuseDown = (Projection == 1u);
  for (uint r0 = 0u; r0 < tile.rows; r0 += 4u) {
    if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint live = min(4u, tile.rows - r0);
    device const bfloat *x = input + ulong(tile.first_row + r0) * p.input_size;
    if (live == 1u)
      exl3_moe_gemv<Codebook, 1, kFuseDown>(x, 1u, tile.first_row + r0, p.input_size, p.output_size, p.n_halfwords,
                                            v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                            simd_lane);
    else if (live == 2u)
      exl3_moe_gemv<Codebook, 2, kFuseDown>(x, 2u, tile.first_row + r0, p.input_size, p.output_size, p.n_halfwords,
                                            v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                            simd_lane);
    else if (live == 3u)
      exl3_moe_gemv<Codebook, 3, kFuseDown>(x, 3u, tile.first_row + r0, p.input_size, p.output_size, p.n_halfwords,
                                            v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                            simd_lane);
    else
      exl3_moe_gemv<Codebook, 4, kFuseDown>(x, 4u, tile.first_row + r0, p.input_size, p.output_size, p.n_halfwords,
                                            v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                            simd_lane);
  }
}

template <uint Codebook, uint Projection>
kernel void moe_exl3_m32(device const bfloat *input [[buffer(0)]],
                         device const MoeTileDescriptor *tiles [[buffer(1)]],
                         device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                         device const uint *slots [[buffer(4)]], constant Exl3MoePassParams &p [[buffer(5)]],
                         constant ulong *chunks [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                         uint simd_lane [[thread_index_in_simdgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float park[8 * EXL3_OUTPUT_BLOCK];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const Exl3ExpertView v = exl3_expert_view<Projection>(tile.expert, p.input_size, p.output_size, p.n_halfwords, slots,
                                                        chunks, p.floor_slots, p.chunk_slots);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  constexpr bool kFuseDown = (Projection == 1u);
  if (tile.rows == 1u)
    exl3_moe_gemv<Codebook, 1, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, park, group.x, simd_group, simd_lane);
  else if (tile.rows == 2u)
    exl3_moe_gemv<Codebook, 2, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, park, group.x, simd_group, simd_lane);
  else if (tile.rows == 3u)
    exl3_moe_gemv<Codebook, 3, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, park, group.x, simd_group, simd_lane);
  else if (tile.rows == 4u)
    exl3_moe_gemv<Codebook, 4, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, park, group.x, simd_group, simd_lane);
  else if (tile.rows <= 8u)
    exl3_moe_sgmatrix<Codebook, 1, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, park, group.x, simd_group,
                                              simd_lane);
  else if (tile.rows <= 16u)
    exl3_moe_sgmatrix<Codebook, 2, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, park, group.x, simd_group,
                                              simd_lane);
  else if (tile.rows <= 24u)
    exl3_moe_sgmatrix<Codebook, 3, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, park, group.x, simd_group,
                                              simd_lane);
  else
    exl3_moe_sgmatrix<Codebook, 4, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, park, group.x, simd_group,
                                              simd_lane);
}

// Split-K MoE down pass for decode tiles (tile.rows <= 8). Zero TG memory, zero barriers.
// Grid: (n_blocks * splits, active_tiles, 1) via down_grid; TG: (256, 1, 1).
template <uint Codebook>
kernel void moe_exl3_m8_down_split(device const bfloat *input [[buffer(0)]],
                                   device const MoeTileDescriptor *tiles [[buffer(1)]],
                                   device const uint *tile_count [[buffer(2)]], device float *partials [[buffer(3)]],
                                   device const uint *slots [[buffer(4)]], constant Exl3MoePassParams &p [[buffer(5)]],
                                   constant ulong *chunks [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const uint n_blocks = p.output_size / EXL3_OUTPUT_BLOCK;
  const uint block_idx = group.x % n_blocks;
  const uint split = group.x / n_blocks;
  if (split >= p.splits) return;
  const MoeTileDescriptor tile = tiles[t];
  const Exl3ExpertView v = exl3_expert_view<2u>(tile.expert, p.input_size, p.output_size, p.n_halfwords, slots, chunks,
                                                p.floor_slots, p.chunk_slots);
  for (uint r0 = 0u; r0 < tile.rows; r0 += 4u) {
    const uint live = min(4u, tile.rows - r0);
    device const bfloat *x = input + ulong(tile.first_row + r0) * p.input_size;
    if (live == 1u)
      exl3_moe_down_split_rows<Codebook, 1>(x, 1u, tile.first_row + r0, p.input_size, p.output_size, p.n_halfwords,
                                            v.trellis, partials, block_idx, split, p.splits, p.routes, simd_group,
                                            simd_lane);
    else if (live == 2u)
      exl3_moe_down_split_rows<Codebook, 2>(x, 2u, tile.first_row + r0, p.input_size, p.output_size, p.n_halfwords,
                                            v.trellis, partials, block_idx, split, p.splits, p.routes, simd_group,
                                            simd_lane);
    else if (live == 3u)
      exl3_moe_down_split_rows<Codebook, 3>(x, 3u, tile.first_row + r0, p.input_size, p.output_size, p.n_halfwords,
                                            v.trellis, partials, block_idx, split, p.splits, p.routes, simd_group,
                                            simd_lane);
    else
      exl3_moe_down_split_rows<Codebook, 4>(x, 4u, tile.first_row + r0, p.input_size, p.output_size, p.n_halfwords,
                                            v.trellis, partials, block_idx, split, p.splits, p.routes, simd_group,
                                            simd_lane);
  }
}

// Reduces split-K MoE down fp32 partials, applies block-128 WHT + svh, and stores bfloat expert outputs.
// Reuses indirect down_grid (group.x >= n_blocks returns immediately); TG: (32, 1, 1).
kernel void moe_exl3_down_finish(device const float *partials [[buffer(0)]],
                                 device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                                 device const uint *slots [[buffer(4)]], constant Exl3MoePassParams &p [[buffer(5)]],
                                 constant ulong *chunks [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint n_blocks = p.output_size / EXL3_OUTPUT_BLOCK;
  if (group.x >= n_blocks) return;
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[tile.expert], 2u);
  const uint out_block = group.x * EXL3_OUTPUT_BLOCK;
  device const half *svh = reinterpret_cast<device const half *>(c.meta) + ulong(c.local) * p.output_size + out_block;
  const float4 scale = float4(float(svh[lane]), float(svh[32u + lane]), float(svh[64u + lane]), float(svh[96u + lane]));
  const ulong split_stride = ulong(p.routes) * p.output_size;
  for (uint r = 0u; r < tile.rows; ++r) {
    const uint dst_row = tile.first_row + r;
    const ulong base = ulong(dst_row) * p.output_size + out_block + lane;
    float4 sum(0.0f);
    for (uint s = 0u; s < p.splits; ++s) {
      const ulong pbase = ulong(s) * split_stride + base;
      sum += float4(partials[pbase], partials[pbase + 32u], partials[pbase + 64u], partials[pbase + 96u]);
    }
    float4 v = hadamard4(hadamard32(sum, lane)) * kExl3Had128Scale * scale;
    output[base + 0u] = bfloat(v.x);
    output[base + 32u] = bfloat(v.y);
    output[base + 64u] = bfloat(v.z);
    output[base + 96u] = bfloat(v.w);
  }
}

#define EXL3_MOE_KERNELS(Cb, Name)                                                                                     \
  template [[host_name("moe_exl3_m8_up_" #Name)]] kernel decltype(moe_exl3_m8<Cb, 1u>) moe_exl3_m8<Cb, 1u>;            \
  template [[host_name("moe_exl3_m32_up_" #Name)]] kernel decltype(moe_exl3_m32<Cb, 1u>) moe_exl3_m32<Cb, 1u>;         \
  template [[host_name("moe_exl3_m8_down_" #Name)]] kernel decltype(moe_exl3_m8<Cb, 2u>) moe_exl3_m8<Cb, 2u>;          \
  template [[host_name("moe_exl3_m8_down_split_" #Name)]] kernel decltype(moe_exl3_m8_down_split<Cb>)                  \
      moe_exl3_m8_down_split<Cb>;                                                                                      \
  template [[host_name("moe_exl3_m32_down_" #Name)]] kernel decltype(moe_exl3_m32<Cb, 2u>) moe_exl3_m32<Cb, 2u>;

EXL3_MOE_KERNELS(Exl3Mul1, mul1)
EXL3_MOE_KERNELS(Exl3Mcg, mcg)
#undef EXL3_MOE_KERNELS

// EXL3 expert load from CPU-staged safetensors bytes into an ExpertChunks slot.
// Repacks trellis plane0 from K-major [K/16, N/16, n/2] to output-tile-major [N/16, K/16, n/2] on the fly.
// Grid: (max_slot_bytes / 16 / 256, jobs, 3 - first_projection), TG: (256, 1, 1).
kernel void moe_exl3_load(device const uchar *staging [[buffer(0)]], device const uint *slots [[buffer(1)]],
                          device const ulong *sources [[buffer(2)]], constant MoeExpertLoadParams &p [[buffer(3)]],
                          constant ulong *chunks [[buffer(4)]], uint3 pos [[thread_position_in_grid]]) {
  const uint z = p.first_projection + pos.z;
  constant MoeExpertLoadProjection &q = p.projections[z];
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[pos.y], z);
  const ulong local = c.local;
  device const ulong *at = sources + (ulong(pos.y) * 3u + z) * 3u;
  const uint i = pos.x;
  const uint off = i * 4u;
  const uint total_words = uint(q.slot_bytes[0] >> 2u);
  if (off < total_words) {
    const uint in_tiles = q.columns >> 4u;
    const uint out_tiles = q.rows >> 4u;
    const uint nwords = q.trellis_code >> 1u;
    device const packed_uchar4 *s0 = reinterpret_cast<device const packed_uchar4 *>(staging + at[0]);
    device packed_uchar4 *d0 = reinterpret_cast<device packed_uchar4 *>(c.w0 + local * q.slot_bytes[0]);
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint word_idx = off + k;
      if (word_idx >= total_words) break;
      const uint dst_tile = word_idx / nwords;
      const uint w = word_idx - dst_tile * nwords;
      const uint tn = dst_tile / in_tiles;
      const uint tk = dst_tile - tn * in_tiles;
      d0[word_idx] = s0[(ulong(tk) * out_tiles + tn) * nwords + w];
    }
  }
  if (ulong(i) * EXL3_MOE_LOAD_BYTES_PER_THREAD < q.slot_bytes[1]) {
    device const packed_uchar4 *s1 = reinterpret_cast<device const packed_uchar4 *>(staging + at[1]);
    device packed_uchar4 *d1 = reinterpret_cast<device packed_uchar4 *>(c.w1 + local * q.slot_bytes[1]);
    d1[off + 0u] = s1[off + 0u];
    d1[off + 1u] = s1[off + 1u];
    d1[off + 2u] = s1[off + 2u];
    d1[off + 3u] = s1[off + 3u];
  }
  if (ulong(i) * EXL3_MOE_LOAD_BYTES_PER_THREAD < q.slot_bytes[2]) {
    device const packed_uchar4 *s2 = reinterpret_cast<device const packed_uchar4 *>(staging + at[2]);
    device packed_uchar4 *d2 = reinterpret_cast<device packed_uchar4 *>(c.meta + local * q.slot_bytes[2]);
    d2[off + 0u] = s2[off + 0u];
    d2[off + 1u] = s2[off + 1u];
    d2[off + 2u] = s2[off + 2u];
    d2[off + 3u] = s2[off + 3u];
  }
}
