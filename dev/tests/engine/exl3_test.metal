// Test kernels for EXL3 codebook parity, 16x16 tile decoding, two-sided block-128 Hadamard GEMM, and ngram_codec
// token embedding decode.
#pragma clang fp reassociate(off)
#include "metal/abi/Exl3.h"
#include "metal/kernels/common/exl3.h"
#include <metal_stdlib>

using namespace metal;

// Decodes all 65,536 16-bit codewords into raw fp16 bits (`codebook`: 0 = MUL1, 1 = MCG).
kernel void exl3_test_codebook(device ushort *out [[buffer(0)]], constant uint &codebook [[buffer(1)]],
                               uint tid [[thread_position_in_grid]]) {
  const uint cw0 = tid * 2u;
  const uint cw1 = cw0 + 1u;
  const half2 vals = codebook == Exl3Mcg ? exl3_decode_mcg_2(uint2(cw0, cw1)) : exl3_decode_mul1_2(uint2(cw0, cw1));
  const ushort2 bits = as_type<ushort2>(vals);
  out[cw0] = bits.x;
  out[cw1] = bits.y;
}

struct Exl3TileTestParams {
  uint tiles;
  uint n_halfwords;
  uint codebook;
};

// Decodes `tiles` 16x16 EXL3 tiles into row-major fp16 `[tiles, 16, 16]`. Grid: (tiles, 1, 1), TG: (32, 1, 1).
kernel void exl3_test_decode_tiles(device const uint *trellis [[buffer(0)]], device ushort *out [[buffer(1)]],
                                   constant Exl3TileTestParams &p [[buffer(2)]],
                                   uint tile_idx [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  if (tile_idx >= p.tiles) return;
  const uint nwords = p.n_halfwords >> 1u;
  device const uint *tw = trellis + ulong(tile_idx) * nwords;
  uint cw[8];
  exl3_lane_codewords(tw, p.n_halfwords, lane, cw);
  half2 v0, v1, v2, v3;
  if (p.codebook == Exl3Mcg) {
    v0 = exl3_decode_mcg_2(uint2(cw[0], cw[1]));
    v1 = exl3_decode_mcg_2(uint2(cw[2], cw[3]));
    v2 = exl3_decode_mcg_2(uint2(cw[4], cw[5]));
    v3 = exl3_decode_mcg_2(uint2(cw[6], cw[7]));
  } else {
    v0 = exl3_decode_mul1_2(uint2(cw[0], cw[1]));
    v1 = exl3_decode_mul1_2(uint2(cw[2], cw[3]));
    v2 = exl3_decode_mul1_2(uint2(cw[4], cw[5]));
    v3 = exl3_decode_mul1_2(uint2(cw[6], cw[7]));
  }
  const uint row0 = (lane & 3u) * 2u;
  const uint col0 = lane >> 2u;
  device ushort *dst = out + ulong(tile_idx) * 256u;
  dst[(row0 + 0u) * 16u + (col0 + 0u)] = as_type<ushort>(v0.x);
  dst[(row0 + 1u) * 16u + (col0 + 0u)] = as_type<ushort>(v0.y);
  dst[(row0 + 8u) * 16u + (col0 + 0u)] = as_type<ushort>(v1.x);
  dst[(row0 + 9u) * 16u + (col0 + 0u)] = as_type<ushort>(v1.y);
  dst[(row0 + 0u) * 16u + (col0 + 8u)] = as_type<ushort>(v2.x);
  dst[(row0 + 1u) * 16u + (col0 + 8u)] = as_type<ushort>(v2.y);
  dst[(row0 + 8u) * 16u + (col0 + 8u)] = as_type<ushort>(v3.x);
  dst[(row0 + 9u) * 16u + (col0 + 8u)] = as_type<ushort>(v3.y);
}

// Block-128 input transform: y = H_128(x * suh). Grid: (width / 128, rows), TG: (128, 1, 1).
kernel void exl3_test_rotate_in(device const bfloat *input [[buffer(0)]], device const half *suh [[buffer(1)]],
                                device bfloat *output [[buffer(2)]], constant Exl3RotateParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[128];
  const uint col = group.x * 128u + tid;
  const ulong at = ulong(group.y) * p.width + col;
  const float v = float(input[at]) * float(suh[col]);
  output[at] = bfloat(exl3_hadamard128(v, buf, tid));
}

struct Exl3GemvTestParams {
  uint rows;
  uint K;
  uint N;
  uint n_halfwords;
  uint codebook;
};

// Reference EXL3 inner matmul + fused output block-128 Hadamard * svh:
//   y[row, col_block] = H_128(x_rot[row, :] @ W_inner[:, col_block]) * svh[col_block]
// Grid: (N / 128, rows), TG: (256, 1, 1) (8 simdgroups, each handling one 16-column strip of the 128-col output block).
kernel void exl3_test_matmul_out(device const bfloat *x_rot [[buffer(0)]], device const uint *trellis [[buffer(1)]],
                                 device const half *svh [[buffer(2)]], device bfloat *output [[buffer(3)]],
                                 constant Exl3GemvTestParams &p [[buffer(4)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float out_buf[128];
  const uint row = group.y;
  const uint out_block = group.x * 128u;
  const uint tn = group.x * 8u + simd_group; // 16-col tile index along N
  const uint in_tiles = p.K >> 4u;
  const uint out_tiles = p.N >> 4u;
  const uint nwords = p.n_halfwords >> 1u;
  const uint row0 = (simd_lane & 3u) * 2u;
  const uint col0 = simd_lane >> 2u;

  device const bfloat *xr = x_rot + ulong(row) * p.K;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint tk = 0u; tk < in_tiles; ++tk) {
    device const uint *tw = trellis + (ulong(tk) * out_tiles + tn) * nwords;
    uint cw[8];
    exl3_lane_codewords(tw, p.n_halfwords, simd_lane, cw);
    half2 v0, v1, v2, v3;
    if (p.codebook == Exl3Mcg) {
      v0 = exl3_decode_mcg_2(uint2(cw[0], cw[1]));
      v1 = exl3_decode_mcg_2(uint2(cw[2], cw[3]));
      v2 = exl3_decode_mcg_2(uint2(cw[4], cw[5]));
      v3 = exl3_decode_mcg_2(uint2(cw[6], cw[7]));
    } else {
      v0 = exl3_decode_mul1_2(uint2(cw[0], cw[1]));
      v1 = exl3_decode_mul1_2(uint2(cw[2], cw[3]));
      v2 = exl3_decode_mul1_2(uint2(cw[4], cw[5]));
      v3 = exl3_decode_mul1_2(uint2(cw[6], cw[7]));
    }
    const uint kbase = tk * 16u + row0;
    const float x0 = float(xr[kbase + 0u]);
    const float x1 = float(xr[kbase + 1u]);
    const float x8 = float(xr[kbase + 8u]);
    const float x9 = float(xr[kbase + 9u]);
    acc0 = fma(x0, float(v0.x), acc0);
    acc0 = fma(x1, float(v0.y), acc0);
    acc0 = fma(x8, float(v1.x), acc0);
    acc0 = fma(x9, float(v1.y), acc0);
    acc1 = fma(x0, float(v2.x), acc1);
    acc1 = fma(x1, float(v2.y), acc1);
    acc1 = fma(x8, float(v3.x), acc1);
    acc1 = fma(x9, float(v3.y), acc1);
  }
  // 4 lanes per column pair (lanes 4*col0 + 0..3): reduce over the 4 lanes with 2 shuffles.
  acc0 += simd_shuffle_xor(acc0, 1u);
  acc0 += simd_shuffle_xor(acc0, 2u);
  acc1 += simd_shuffle_xor(acc1, 1u);
  acc1 += simd_shuffle_xor(acc1, 2u);
  if ((simd_lane & 3u) == 0u) {
    out_buf[simd_group * 16u + col0] = acc0;
    out_buf[simd_group * 16u + col0 + 8u] = acc1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = simd_group * 32u + simd_lane;
  // All 256 threads participate in the 128-point WHT barriers (threads 0..127 compute the 128 outputs).
  float v = tid < 128u ? hadamard32(out_buf[tid], tid & 31u) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) out_buf[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) {
    const float peer = out_buf[tid ^ 32u];
    v = (tid & 32u) ? peer - v : v + peer;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) out_buf[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) {
    const float peer = out_buf[tid ^ 64u];
    v = (tid & 64u) ? peer - v : v + peer;
    const uint col = out_block + tid;
    output[ulong(row) * p.N + col] = bfloat(v * kExl3Had128Scale * float(svh[col]));
  }
}

// EXL3 ngram_codec token embedding decode. Grid: (groups, rows), TG: (256, 1, 1).
kernel void exl3_test_embed(device const ushort *rows_trellis [[buffer(0)]], device const half *signs [[buffer(1)]],
                            device bfloat *output [[buffer(2)]], constant Exl3EmbedParams &p [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[256];
  const uint row = group.y;
  const uint g = group.x;
  const uint group_words = 1u + 16u * p.k_bits;
  device const ushort *gw = rows_trellis + ulong(row) * p.row_words + ulong(g) * group_words;
  device const half *gs = signs + ulong(g) * EXL3_EMBED_GROUP;
  const float val = exl3_embed_decode_group(gw, p.k_bits, gs, buf, tid);
  const uint col = g * EXL3_EMBED_GROUP + tid;
  if (col < p.hidden) output[ulong(row) * p.hidden + col] = bfloat(val);
}
