// EXL3 ngram_codec token embedding gather kernels (resident or SparseRowStore-streamed rows).
// Grid: (groups, rows, 1), TG: (256, 1, 1).
#pragma clang fp reassociate(off)
#include "metal/abi/Exl3.h"
#include "metal/kernels/common/exl3.h"
#include <metal_stdlib>

using namespace metal;

template <typename OutT>
inline void exl3_embed_impl(device const uint *tokens, device const ushort *rows_trellis, device const half *signs,
                            device OutT *output, constant Exl3EmbedParams &p, threadgroup float *buf, uint2 group,
                            uint tid) {
  const uint row = group.y;
  if (row >= p.rows) return;
  const uint g = group.x;
  const uint token = tokens[row];
  const uint group_words = 1u + 16u * p.k_bits;
  device const ushort *gw = rows_trellis + ulong(token) * p.row_words + ulong(g) * group_words;
  device const half *gs = signs + ulong(g) * EXL3_EMBED_GROUP;
  const float val = exl3_embed_decode_group(gw, p.k_bits, gs, buf, tid);
  const uint col = g * EXL3_EMBED_GROUP + tid;
  if (col < p.hidden) output[ulong(row) * p.hidden + col] = OutT(val);
}

kernel void exl3_embed(device const uint *tokens [[buffer(0)]], device const ushort *rows_trellis [[buffer(1)]],
                       device const half *signs [[buffer(2)]], device bfloat *output [[buffer(3)]],
                       constant Exl3EmbedParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[EXL3_EMBED_GROUP];
  exl3_embed_impl<bfloat>(tokens, rows_trellis, signs, output, p, buf, group, tid);
}

kernel void exl3_embed_f32(device const uint *tokens [[buffer(0)]], device const ushort *rows_trellis [[buffer(1)]],
                           device const half *signs [[buffer(2)]], device float *output [[buffer(3)]],
                           constant Exl3EmbedParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[EXL3_EMBED_GROUP];
  exl3_embed_impl<float>(tokens, rows_trellis, signs, output, p, buf, group, tid);
}
