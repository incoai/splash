// EXL3 routed MoE kernels (ungated ClampedSquare MoE, e.g. NemoChonk-Nano-95B-A7B-Preview-exl3).
// Expert chunk layout per projection z (1 = up/w1, 2 = down/w2):
//   c.w0   : trellis [K/16, N/16, n/2] uint32 per slot
//   c.w1   : suh     [K] fp16 input signs per slot
//   c.meta : svh     [N] fp16 output signs/scales per slot
// The up pass fuses H_128(z) * svh1 -> ClampedSquare -> * suh2 -> H_128 into one epilogue (zero extra traffic).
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

// Fused MoE row gather + per-expert block-128 Hadamard input rotation for w1 (projection 1's c.w1 = suh1).
// Grid: (max_tiles, K / 128, 1), TG: (128, 1, 1).
kernel void moe_exl3_gather_rotate_in(device const bfloat *input [[buffer(0)]],
                                      device const uint *grouped_routes [[buffer(1)]],
                                      device const MoeTileDescriptor *tiles [[buffer(2)]],
                                      device const uint *tile_count [[buffer(3)]],
                                      device const uint *slots [[buffer(4)]],
                                      device bfloat *grouped_input [[buffer(5)]],
                                      constant Exl3MoeRotateParams &p [[buffer(6)]],
                                      constant ulong *chunks [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[EXL3_HAD_DIM];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.x;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[tile.expert], 1u);
  const uint col = group.y * EXL3_HAD_DIM + tid;
  const float sign = float(reinterpret_cast<device const half *>(c.w1)[ulong(c.local) * p.width + col]);
  for (uint r = 0u; r < tile.rows; ++r) {
    const uint dst_row = tile.first_row + r;
    const uint src_row = grouped_routes[dst_row] / p.routes_per_row;
    const float v = float(input[ulong(src_row) * p.width + col]) * sign;
    grouped_input[ulong(dst_row) * p.width + col] = bfloat(exl3_hadamard128(v, buf, tid));
  }
}

namespace {

inline float exl3_moe_had128_tg256(threadgroup float *buf, uint tid) {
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

inline float exl3_moe_wht128_pair(threadgroup float *rbuf, bool live_r, float init_val, uint sub_tid) {
  float v = live_r ? hadamard32(init_val, sub_tid & 31u) : 0.0f;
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return v * kExl3Had128Scale;
}

template <uint Codebook, ushort R>
inline void exl3_moe_strip_gemv(device const bfloat *x, uint live_rows, uint K, uint out_tiles, uint tn, uint n_hw,
                                device const uint *trellis, uint lane, thread float (&acc0)[R],
                                thread float (&acc1)[R]) {
  const uint in_tiles = K >> 4u;
  const uint nwords = n_hw >> 1u;
  const uint row0 = (lane & 3u) * 2u;
  device const bfloat *row_ptr[R];
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    row_ptr[r] = x + ulong(min(uint(r), live_rows - 1u)) * K + row0;
    acc0[r] = 0.0f;
    acc1[r] = 0.0f;
  }
  for (uint tk = 0u; tk < in_tiles; ++tk) {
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

// Register GEMV for MoE up (FuseDownRot = true) or down (FuseDownRot = false).
template <uint Codebook, ushort R, bool FuseDownRot>
__attribute__((noinline)) void exl3_moe_gemv(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                             uint n_hw, device const uint *trellis, device const half *svh,
                                             device const half *suh_down, device bfloat *output,
                                             threadgroup float *out_buf, uint block_idx, uint sg, uint lane) {
  const uint out_tiles = N >> 4u;
  const uint tn = block_idx * 8u + sg;
  const uint col0 = lane >> 2u;
  const uint tid = sg * 32u + lane;
  float acc0[R], acc1[R];
  exl3_moe_strip_gemv<Codebook, R>(x, live_rows, K, out_tiles, tn, n_hw, trellis, lane, acc0, acc1);
  const uint out_block = block_idx * EXL3_OUTPUT_BLOCK;
  const float s_out = tid < EXL3_OUTPUT_BLOCK ? float(svh[out_block + tid]) : 0.0f;
  const float s_dn = (FuseDownRot && tid < EXL3_OUTPUT_BLOCK) ? float(suh_down[out_block + tid]) : 1.0f;
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    if (r >= live_rows) break;
    if ((lane & 3u) == 0u) {
      out_buf[sg * 16u + col0] = acc0[r];
      out_buf[sg * 16u + col0 + 8u] = acc1[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = exl3_moe_had128_tg256(out_buf, tid) * s_out;
    if constexpr (FuseDownRot) {
      // Round ClampedSquare to bf16 before applying suh2 + H_128, matching unfused up -> down input transform.
      const float h = float(bfloat(ClampedSquare::value(v))) * s_dn;
      if (tid < EXL3_OUTPUT_BLOCK) out_buf[tid] = h;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      v = exl3_moe_had128_tg256(out_buf, tid);
    }
    if (tid < EXL3_OUTPUT_BLOCK) output[ulong(first_row + r) * N + out_block + tid] = bfloat(v);
  }
}

// Direct Apple9 simdgroup_matrix MoE pass for 5..32 rows (4 KB TG memory, 8 simdgroups = 128 output cols).
template <uint Codebook, ushort RB, bool FuseDownRot>
__attribute__((noinline)) void exl3_moe_sgmatrix(device const bfloat *x, uint live_rows, uint first_row, uint K, uint N,
                                                 uint n_hw, device const uint *trellis, device const half *svh,
                                                 device const half *suh_down, device bfloat *output,
                                                 threadgroup half *stage_all, uint block_idx, uint sg, uint lane) {
  const uint in_tiles = K >> 4u;
  const uint out_tiles = N >> 4u;
  const uint tn = block_idx * 8u + sg;
  const uint nwords = n_hw >> 1u;
  const uint row0 = (lane & 3u) * 2u;
  const uint col0 = lane >> 2u;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  threadgroup half *my_stage = stage_all + sg * 256u;

  device const bfloat *row_ptr[RB];
#pragma unroll
  for (ushort r = 0; r < RB; ++r) {
    row_ptr[r] = x + ulong(min(uint(r) * 8u + uint(l.fm), live_rows - 1u)) * K + l.fn;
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
  threadgroup float *park = reinterpret_cast<threadgroup float *>(stage_all);
  const uint tid = sg * 32u + lane;
  const uint half_id = tid >> 7u;
  const uint sub_tid = tid & 127u;
  const uint out_block = block_idx * EXL3_OUTPUT_BLOCK;
  const float s_out = float(svh[out_block + sub_tid]);
  const float s_dn = FuseDownRot ? float(suh_down[out_block + sub_tid]) : 1.0f;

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
    for (uint rr = 0u; rr < slice; rr += 2u) {
      const uint my_r = rr + half_id;
      const bool live_r = my_r < slice;
      threadgroup float *rbuf = park + my_r * 128u;
      float v = exl3_moe_wht128_pair(rbuf, live_r, live_r ? rbuf[sub_tid] : 0.0f, sub_tid) * s_out;
      if constexpr (FuseDownRot) {
        const float h = live_r ? float(bfloat(ClampedSquare::value(v))) * s_dn : 0.0f;
        v = exl3_moe_wht128_pair(rbuf, live_r, h, sub_tid);
      }
      if (live_r) output[ulong(first_row + r0 + my_r) * N + out_block + sub_tid] = bfloat(v);
    }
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

template <uint Codebook, uint Projection>
kernel void moe_exl3_m8(device const bfloat *input [[buffer(0)]],
                        device const MoeTileDescriptor *tiles [[buffer(1)]],
                        device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                        device const uint *slots [[buffer(4)]], constant Exl3MoePassParams &p [[buffer(5)]],
                        constant ulong *chunks [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                        uint simd_lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float out_buf[EXL3_OUTPUT_BLOCK];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const Exl3ExpertView v = exl3_expert_view<Projection>(tile.expert, p.input_size, p.output_size, p.n_halfwords, slots,
                                                        chunks, p.floor_slots, p.chunk_slots);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  constexpr bool kFuseDown = (Projection == 1u);
  if (tile.rows == 1u)
    exl3_moe_gemv<Codebook, 1, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                          simd_lane);
  else if (tile.rows == 2u)
    exl3_moe_gemv<Codebook, 2, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                          simd_lane);
  else if (tile.rows == 3u)
    exl3_moe_gemv<Codebook, 3, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                          simd_lane);
  else if (tile.rows == 4u)
    exl3_moe_gemv<Codebook, 4, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                          simd_lane);
  else
    exl3_moe_gemv<Codebook, 8, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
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
  alignas(16) threadgroup half stage[8 * 256];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const Exl3ExpertView v = exl3_expert_view<Projection>(tile.expert, p.input_size, p.output_size, p.n_halfwords, slots,
                                                        chunks, p.floor_slots, p.chunk_slots);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  constexpr bool kFuseDown = (Projection == 1u);
  threadgroup float *out_buf = reinterpret_cast<threadgroup float *>(stage);
  if (tile.rows == 1u)
    exl3_moe_gemv<Codebook, 1, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                          simd_lane);
  else if (tile.rows == 2u)
    exl3_moe_gemv<Codebook, 2, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                          simd_lane);
  else if (tile.rows == 3u)
    exl3_moe_gemv<Codebook, 3, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                          simd_lane);
  else if (tile.rows == 4u)
    exl3_moe_gemv<Codebook, 4, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                          v.trellis, v.svh, v.suh_down, output, out_buf, group.x, simd_group,
                                          simd_lane);
  else if (tile.rows <= 8u)
    exl3_moe_sgmatrix<Codebook, 1, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, stage, group.x, simd_group,
                                              simd_lane);
  else if (tile.rows <= 16u)
    exl3_moe_sgmatrix<Codebook, 2, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, stage, group.x, simd_group,
                                              simd_lane);
  else if (tile.rows <= 24u)
    exl3_moe_sgmatrix<Codebook, 3, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, stage, group.x, simd_group,
                                              simd_lane);
  else
    exl3_moe_sgmatrix<Codebook, 4, kFuseDown>(x, tile.rows, tile.first_row, p.input_size, p.output_size, p.n_halfwords,
                                              v.trellis, v.svh, v.suh_down, output, stage, group.x, simd_group,
                                              simd_lane);
}

#define EXL3_MOE_KERNELS(Cb, Name)                                                                                     \
  template [[host_name("moe_exl3_m8_up_" #Name)]] kernel decltype(moe_exl3_m8<Cb, 1u>) moe_exl3_m8<Cb, 1u>;            \
  template [[host_name("moe_exl3_m32_up_" #Name)]] kernel decltype(moe_exl3_m32<Cb, 1u>) moe_exl3_m32<Cb, 1u>;         \
  template [[host_name("moe_exl3_m8_down_" #Name)]] kernel decltype(moe_exl3_m8<Cb, 2u>) moe_exl3_m8<Cb, 2u>;          \
  template [[host_name("moe_exl3_m32_down_" #Name)]] kernel decltype(moe_exl3_m32<Cb, 2u>) moe_exl3_m32<Cb, 2u>;

EXL3_MOE_KERNELS(Exl3Mul1, mul1)
EXL3_MOE_KERNELS(Exl3Mcg, mcg)
#undef EXL3_MOE_KERNELS

// Zero-repack EXL3 expert load from CPU-staged safetensors bytes into an ExpertChunks slot.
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
  if (ulong(i) * EXL3_MOE_LOAD_BYTES_PER_THREAD < q.slot_bytes[0]) {
    device const packed_uchar4 *s0 = reinterpret_cast<device const packed_uchar4 *>(staging + at[0]);
    device packed_uchar4 *d0 = reinterpret_cast<device packed_uchar4 *>(c.w0 + local * q.slot_bytes[0]);
    d0[off + 0u] = s0[off + 0u];
    d0[off + 1u] = s0[off + 1u];
    d0[off + 2u] = s0[off + 2u];
    d0[off + 3u] = s0[off + 3u];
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
