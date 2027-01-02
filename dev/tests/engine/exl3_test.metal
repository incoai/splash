// Test kernels for exhaustive EXL3 codebook (65,536 states) and 16x16 tile decoding parity.
#pragma clang fp reassociate(off)
#include "metal/abi/Exl3.h"
#include "metal/kernels/common/exl3.h"
#include <metal_stdlib>

using namespace metal;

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
