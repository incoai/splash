// EXL3 routed MoE kernels (ungated ClampedSquare MoE, e.g. NemoChonk-Nano-95B-A7B-Preview-exl3).
// Expert chunk layout per projection z (1 = up/w1, 2 = down/w2):
//   c.w0   : trellis [N/16, K/16, n/2] uint32 per slot (output-tile-major, repacked by moe_exl3_load)
//   c.w1   : suh     [K] fp16 input signs per slot
//   c.meta : svh     [N] fp16 output signs/scales per slot
// Rotated MoE activations (grouped_input and expert_intermediate) are written in intra-16 GEMV lane order
// p(i) = ((i & 6) << 1) | ((i >> 3) << 1) | (i & 1) so GEMV reads one coalesced bfloat4 per K-tile and sgmatrix
// reads contiguous pairs (p(fm), p(fm) + 2). The up pass fuses H_128(z)*svh1 -> ClampedSquare -> *suh2 -> H_128.
#pragma clang fp reassociate(off)
#include "metal/abi/Exl3.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/exl3.h"
#include "metal/kernels/common/moe_expert_chunk.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"
#include <metal_stdlib>

using namespace metal;

constant uint kExl3Rate [[function_constant(EXL3_CONSTANT_RATE)]];
constant bool kExl3RateDefined = is_function_constant_defined(kExl3Rate);

// Maps linear index inside a 32-element pair of 16-wide K-tiles to GEMV lane order: (0,1,8,9, 2,3,10,11, ...).
inline uint exl3_lane_perm32(uint lane) {
  return (lane & 16u) | ((lane & 6u) << 1u) | ((lane & 8u) >> 2u) | (lane & 1u);
}

// Fused MoE row gather + per-expert block-128 Hadamard input rotation for w1 (writes lane-ordered bfloat).
// Also zeros the per-(tile, block) atomic counters past MoeTileCount when down_splits > 1.
// Grid: (max_tiles, K / 128, 1), TG: (32, 1, 1).
kernel void moe_exl3_gather_rotate_in(device const bfloat *input [[buffer(0)]],
                                      device const uint *grouped_routes [[buffer(1)]],
                                      device const MoeTileDescriptor *tiles [[buffer(2)]],
                                      device uint *tile_count [[buffer(3)]],
                                      device const uint *slots [[buffer(4)]],
                                      device bfloat *grouped_input [[buffer(5)]],
                                      constant Exl3MoeRotateParams &p [[buffer(6)]],
                                      constant ulong *chunks [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.x;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  if (p.down_splits > 1u && lane == 0u) {
    const uint n_blocks = p.width / EXL3_HAD_DIM;
    tile_count[sizeof(MoeTileCount) / sizeof(uint) + t * n_blocks + group.y] = 0u;
  }
  const MoeTileDescriptor tile = tiles[t];
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[tile.expert], 1u);
  const uint block = group.y * EXL3_HAD_DIM;
  const uint col = block + lane;
  const uint dst_col = block + exl3_lane_perm32(lane);
  device const half *suh = reinterpret_cast<device const half *>(c.w1) + ulong(c.local) * p.width + col;
  const float4 sign = float4(float(suh[0u]), float(suh[32u]), float(suh[64u]), float(suh[96u]));
  for (uint r = 0u; r < tile.rows; ++r) {
    const uint dst_row = tile.first_row + r;
    const uint src_row = grouped_routes[dst_row] / p.routes_per_row;
    const ulong src = ulong(src_row) * p.width + col;
    const ulong dst = ulong(dst_row) * p.width + dst_col;
    float4 v = float4(float(input[src]), float(input[src + 32u]), float(input[src + 64u]), float(input[src + 96u])) * sign;
    v = hadamard4(hadamard32(v, lane)) * kExl3Had128Scale;
    grouped_input[dst] = bfloat(v.x);
    grouped_input[dst + 32u] = bfloat(v.y);
    grouped_input[dst + 64u] = bfloat(v.z);
    grouped_input[dst + 96u] = bfloat(v.w);
  }
}

namespace {

// Single-simdgroup 128-point WHT + svh (+ fused ClampedSquare -> * suh_down -> WHT in lane order for up pass).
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
  const uint dst_lane = FuseDownRot ? exl3_lane_perm32(lane) : lane;
  const ulong base = ulong(dst_row) * N + out_block + dst_lane;
  output[base + 0u] = bfloat(v.x);
  output[base + 32u] = bfloat(v.y);
  output[base + 64u] = bfloat(v.z);
  output[base + 96u] = bfloat(v.w);
}

// 128-thread (4 sg x 2 tiles = 32 cols/sg) dual-tile register GEMV with coalesced bfloat4 lane-ordered loads
// and factored MUL1 scale/bias hoisted outside the K-loop.
template <uint Codebook, ushort R>
inline void exl3_moe_pair_gemv(device const bfloat *x, uint live_rows, uint K, uint tn0, uint n_hw,
                               device const uint *trellis, uint lane, uint tk_begin, uint tk_end,
                               thread float (&acc)[R][4]) {
  const uint rate = kExl3RateDefined ? kExl3Rate : 0u;
  const uint in_tiles = K >> 4u;
  const uint nwords = (rate ? rate : n_hw) >> 1u;
  const ulong strip_stride = ulong(in_tiles) * nwords;
  device const uint *tw0 = trellis + (ulong(tn0) * in_tiles + tk_begin) * nwords;
  device const uint *tw1 = tw0 + strip_stride;
  device const bfloat *x_base = x + (lane & 3u) * 4u;
  float sumx[R];
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    acc[r][0] = 0.0f;
    acc[r][1] = 0.0f;
    acc[r][2] = 0.0f;
    acc[r][3] = 0.0f;
    sumx[r] = 0.0f;
  }
  const auto dec = [](uint2 cw) {
    if constexpr (Codebook == Exl3Mul1) return exl3_decode_mul1_raw_2(cw);
    else return exl3_decode_mcg_2(cw);
  };
  for (uint tk = tk_begin; tk < tk_end; ++tk, tw0 += nwords, tw1 += nwords) {
    uint cw0[8], cw1[8];
    exl3_lane_codewords_fc(tw0, n_hw, rate, lane, cw0);
    exl3_lane_codewords_fc(tw1, n_hw, rate, lane, cw1);
    const uint kb = tk * 16u;
    float4 xv[R];
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      const uint row = (R == 1) ? 0u : min(uint(r), live_rows - 1u);
      xv[r] = float4(*reinterpret_cast<device const bfloat4 *>(x_base + ulong(row) * K + kb));
      if constexpr (Codebook == Exl3Mul1) sumx[r] += (xv[r].x + xv[r].y) + (xv[r].z + xv[r].w);
    }
    const half2 v0 = dec(uint2(cw0[0], cw0[1]));
    const half2 v1 = dec(uint2(cw0[2], cw0[3]));
    const half2 v2 = dec(uint2(cw0[4], cw0[5]));
    const half2 v3 = dec(uint2(cw0[6], cw0[7]));
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      acc[r][0] = fma(xv[r].x, float(v0.x), fma(xv[r].y, float(v0.y), fma(xv[r].z, float(v1.x), fma(xv[r].w, float(v1.y), acc[r][0]))));
      acc[r][1] = fma(xv[r].x, float(v2.x), fma(xv[r].y, float(v2.y), fma(xv[r].z, float(v3.x), fma(xv[r].w, float(v3.y), acc[r][1]))));
    }
    const half2 w0 = dec(uint2(cw1[0], cw1[1]));
    const half2 w1 = dec(uint2(cw1[2], cw1[3]));
    const half2 w2 = dec(uint2(cw1[4], cw1[5]));
    const half2 w3 = dec(uint2(cw1[6], cw1[7]));
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      acc[r][2] = fma(xv[r].x, float(w0.x), fma(xv[r].y, float(w0.y), fma(xv[r].z, float(w1.x), fma(xv[r].w, float(w1.y), acc[r][2]))));
      acc[r][3] = fma(xv[r].x, float(w2.x), fma(xv[r].y, float(w2.y), fma(xv[r].z, float(w3.x), fma(xv[r].w, float(w3.y), acc[r][3]))));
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

// 128-thread (4 sg x 2 tiles = 32 cols/sg) dual-tile register-only Apple9 simdgroup_matrix reading lane-ordered x.
template <uint Codebook, ushort RB>
inline void exl3_moe_pair_smat(device const bfloat *x, uint live_rows, uint K, uint tn0, uint n_hw,
                               device const uint *trellis, uint tk_begin, uint tk_end, sgmatrix::Lane l,
                               thread float2 (&acc)[RB][4]) {
  const uint rate = kExl3RateDefined ? kExl3Rate : 0u;
  const uint in_tiles = K >> 4u;
  const uint nwords = (rate ? rate : n_hw) >> 1u;
  const uint g = uint(l.fm) * 4u + (uint(l.fn) >> 1u);
  const uint p_fm = ((uint(l.fm) & 6u) << 1u) | (uint(l.fm) & 1u);
  device const bfloat *xr0[RB], *xr1[RB];
  float2 sumx[RB];
#pragma unroll
  for (ushort r = 0; r < RB; ++r) {
    xr0[r] = x + ulong(min(uint(r) * 8u + uint(l.fn), live_rows - 1u)) * K + p_fm;
    xr1[r] = x + ulong(min(uint(r) * 8u + uint(l.fn) + 1u, live_rows - 1u)) * K + p_fm;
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
      b1[r] = half2(half(xr0[r][kb + 2u]), half(xr1[r][kb + 2u]));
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

// 128-thread GEMV epilogue for rows 1..4 (1 barrier total).
template <uint Codebook, ushort R, bool FuseDownRot>
__attribute__((noinline)) void exl3_moe_gemv(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                             uint n_hw, device const uint *trellis, device const half *svh,
                                             device const half *suh_down, device bfloat *output,
                                             threadgroup float *out_buf, uint block_idx, uint sg, uint lane) {
  const uint col0 = lane >> 2u;
  float acc[R][4];
  exl3_moe_pair_gemv<Codebook, R>(x, live_rows, K, block_idx * 8u + sg * 2u, n_hw, trellis, lane, 0u, K >> 4u, acc);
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
    exl3_moe_finish_row_sg<FuseDownRot>(out_buf + sg * EXL3_OUTPUT_BLOCK, svh, suh_down, output, first_row + sg, N,
                                        block_idx * EXL3_OUTPUT_BLOCK, lane);
  }
}

// 128-thread sgmatrix epilogue for rows 5..32 (4 KB TG park, zero K-loop staging/barriers).
template <uint Codebook, ushort RB, bool FuseDownRot>
__attribute__((noinline)) void exl3_moe_sgmatrix(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                                 uint n_hw, device const uint *trellis, device const half *svh,
                                                 device const half *suh_down, device bfloat *output,
                                                 threadgroup float *park, uint block_idx, uint sg, uint lane) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[RB][4];
  exl3_moe_pair_smat<Codebook, RB>(x, live_rows, K, block_idx * 8u + sg * 2u, n_hw, trellis, 0u, K >> 4u, l, acc);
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
      exl3_moe_finish_row_sg<FuseDownRot>(park + r * EXL3_OUTPUT_BLOCK, svh, suh_down, output, first_row + r0 + r, N,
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

// Decode MoE pass (tile.rows <= 8): 128-thread dual-tile GEMV for 1..4 rows, single-pass sgmatrix for 5..8 rows.
template <uint Codebook, uint Projection>
kernel void moe_exl3_m8(device const bfloat *input [[buffer(0)]],
                        device const MoeTileDescriptor *tiles [[buffer(1)]],
                        device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                        device const uint *slots [[buffer(4)]], constant Exl3MoePassParams &p [[buffer(5)]],
                        constant ulong *chunks [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                        uint simd_lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float out_buf[8 * EXL3_OUTPUT_BLOCK];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const Exl3ExpertView v = exl3_expert_view<Projection>(tile.expert, p.input_size, p.output_size, p.n_halfwords, slots,
                                                        chunks, p.floor_slots, p.chunk_slots);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  constexpr bool kFuseDown = (Projection == 1u);
  if (tile.rows == 1u)
    exl3_moe_gemv<Codebook, 1, kFuseDown>(x, 1u, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group, simd_lane);
  else if (tile.rows == 2u)
    exl3_moe_gemv<Codebook, 2, kFuseDown>(x, 2u, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group, simd_lane);
  else if (tile.rows == 3u)
    exl3_moe_gemv<Codebook, 3, kFuseDown>(x, 3u, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group, simd_lane);
  else if (tile.rows == 4u)
    exl3_moe_gemv<Codebook, 4, kFuseDown>(x, 4u, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group, simd_lane);
  else
    exl3_moe_sgmatrix<Codebook, 1, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                              simd_lane);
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

namespace {

template <uint Codebook, ushort R>
__attribute__((noinline)) void exl3_moe_down_split_gemv(device const bfloat *x, uint live_rows, uint first_row, uint K,
                                                        uint N, uint n_hw, device const uint *trellis,
                                                        device coherent(device) float *partials, uint block_idx,
                                                        uint split, uint splits, uint routes, uint sg, uint lane) {
  const uint in_tiles = K >> 4u;
  const uint tk_begin = (in_tiles * split) / splits;
  const uint tk_end = (in_tiles * (split + 1u)) / splits;
  const uint col0 = lane >> 2u;
  float acc[R][4];
  exl3_moe_pair_gemv<Codebook, R>(x, live_rows, K, block_idx * 8u + sg * 2u, n_hw, trellis, lane, tk_begin, tk_end,
                                  acc);
  if ((lane & 3u) != 0u) return;
  const uint col = block_idx * EXL3_OUTPUT_BLOCK + sg * 32u + col0;
  const ulong plane_off = ulong(split) * routes;
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    if (r >= live_rows) break;
    const ulong dst = (plane_off + first_row + r) * N + col;
    partials[dst + 0u] = acc[r][0];
    partials[dst + 8u] = acc[r][1];
    partials[dst + 16u] = acc[r][2];
    partials[dst + 24u] = acc[r][3];
  }
}

template <uint Codebook>
__attribute__((noinline)) void exl3_moe_down_split_smat(device const bfloat *x, uint live_rows, uint first_row, uint K,
                                                        uint N, uint n_hw, device const uint *trellis,
                                                        device coherent(device) float *partials, uint block_idx,
                                                        uint split, uint splits, uint routes, uint sg, uint lane) {
  const uint in_tiles = K >> 4u;
  const uint tk_begin = (in_tiles * split) / splits;
  const uint tk_end = (in_tiles * (split + 1u)) / splits;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[1][4];
  exl3_moe_pair_smat<Codebook, 1>(x, live_rows, K, block_idx * 8u + sg * 2u, n_hw, trellis, tk_begin, tk_end, l, acc);
  if (uint(l.fn) >= live_rows) return;
  const uint col = block_idx * EXL3_OUTPUT_BLOCK + sg * 32u + uint(l.fm);
  const ulong plane_off = ulong(split) * routes;
  const ulong r0 = (plane_off + first_row + uint(l.fn)) * N + col;
  partials[r0 + 0u] = acc[0][0].x;
  partials[r0 + 8u] = acc[0][1].x;
  partials[r0 + 16u] = acc[0][2].x;
  partials[r0 + 24u] = acc[0][3].x;
  if (uint(l.fn) + 1u < live_rows) {
    const ulong r1 = (plane_off + first_row + uint(l.fn) + 1u) * N + col;
    partials[r1 + 0u] = acc[0][0].y;
    partials[r1 + 8u] = acc[0][1].y;
    partials[r1 + 16u] = acc[0][2].y;
    partials[r1 + 24u] = acc[0][3].y;
  }
}

} // namespace

// Single-dispatch atomic split-K MoE down pass for decode tiles (tile.rows <= 8), zero separate finish dispatch.
// Grid: (n_blocks * splits, active_tiles, 1) via down_grid; TG: (128, 1, 1).
template <uint Codebook>
kernel void moe_exl3_m8_down_split(device const bfloat *input [[buffer(0)]],
                                   device const MoeTileDescriptor *tiles [[buffer(1)]],
                                   device uint *tile_count [[buffer(2)]],
                                   device coherent(device) float *partials [[buffer(3)]],
                                   device bfloat *output [[buffer(4)]], device const uint *slots [[buffer(5)]],
                                   constant Exl3MoePassParams &p [[buffer(6)]], constant ulong *chunks [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint arrival;
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const uint n_blocks = p.output_size / EXL3_OUTPUT_BLOCK;
  const uint block_idx = group.x % n_blocks;
  const uint split = group.x / n_blocks;
  if (split >= p.splits) return;
  const MoeTileDescriptor tile = tiles[t];
  const Exl3ExpertView v = exl3_expert_view<2u>(tile.expert, p.input_size, p.output_size, p.n_halfwords, slots, chunks,
                                                p.floor_slots, p.chunk_slots);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  if (tile.rows == 1u)
    exl3_moe_down_split_gemv<Codebook, 1>(x, 1u, tile.first_row, p.input_size, p.output_size, p.n_halfwords, v.trellis,
                                          partials, block_idx, split, p.splits, p.routes, simd_group, simd_lane);
  else if (tile.rows == 2u)
    exl3_moe_down_split_gemv<Codebook, 2>(x, 2u, tile.first_row, p.input_size, p.output_size, p.n_halfwords, v.trellis,
                                          partials, block_idx, split, p.splits, p.routes, simd_group, simd_lane);
  else if (tile.rows == 3u)
    exl3_moe_down_split_gemv<Codebook, 3>(x, 3u, tile.first_row, p.input_size, p.output_size, p.n_halfwords, v.trellis,
                                          partials, block_idx, split, p.splits, p.routes, simd_group, simd_lane);
  else if (tile.rows == 4u)
    exl3_moe_down_split_gemv<Codebook, 4>(x, 4u, tile.first_row, p.input_size, p.output_size, p.n_halfwords, v.trellis,
                                          partials, block_idx, split, p.splits, p.routes, simd_group, simd_lane);
  else
    exl3_moe_down_split_smat<Codebook>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                       v.trellis, partials, block_idx, split, p.splits, p.routes, simd_group,
                                       simd_lane);
  device atomic_uint *counter =
      reinterpret_cast<device atomic_uint *>(tile_count + sizeof(MoeTileCount) / sizeof(uint)) + t * n_blocks +
      block_idx;
  if (!split_arrive_last(counter, p.splits, tid, &arrival)) return;
  const uint out_block = block_idx * EXL3_OUTPUT_BLOCK;
  const uint col = out_block + simd_lane;
  const float4 scale =
      float4(float(v.svh[col]), float(v.svh[col + 32u]), float(v.svh[col + 64u]), float(v.svh[col + 96u]));
  const ulong split_stride = ulong(p.routes) * p.output_size;
  for (uint r = simd_group; r < tile.rows; r += 4u) {
    const ulong base = ulong(tile.first_row + r) * p.output_size + col;
    float4 sum(0.0f);
    for (uint s = 0u; s < p.splits; ++s) {
      const ulong at = ulong(s) * split_stride + base;
      sum += float4(partials[at], partials[at + 32u], partials[at + 64u], partials[at + 96u]);
    }
    const float4 y = hadamard4(hadamard32(sum, simd_lane)) * kExl3Had128Scale * scale;
    output[base + 0u] = bfloat(y.x);
    output[base + 32u] = bfloat(y.y);
    output[base + 64u] = bfloat(y.z);
    output[base + 96u] = bfloat(y.w);
  }
  split_release(counter, tid);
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
    device packed_uchar4 *dp0 = reinterpret_cast<device packed_uchar4 *>(c.w0 + local * q.slot_bytes[0]);
    if ((nwords & 3u) == 0u && off + 3u < total_words) {
      // Fast path for rates divisible by 8 (n = 32, 40, 64, 96, 128): all 4 words lie in one tile.
      const uint dst_tile = off / nwords;
      const uint w = off - dst_tile * nwords;
      const uint tn = dst_tile / in_tiles;
      const uint tk = dst_tile - tn * in_tiles;
      const ulong src_word = (ulong(tk) * out_tiles + tn) * nwords + w;
      dp0[off + 0u] = s0[src_word + 0u];
      dp0[off + 1u] = s0[src_word + 1u];
      dp0[off + 2u] = s0[src_word + 2u];
      dp0[off + 3u] = s0[src_word + 3u];
    } else {
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint word_idx = off + k;
        if (word_idx >= total_words) break;
        const uint dst_tile = word_idx / nwords;
        const uint w = word_idx - dst_tile * nwords;
        const uint tn = dst_tile / in_tiles;
        const uint tk = dst_tile - tn * in_tiles;
        dp0[word_idx] = s0[(ulong(tk) * out_tiles + tn) * nwords + w];
      }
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
