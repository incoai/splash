#include <metal_stdlib>
using namespace metal;
#include "metal/abi/Gguf.h"

// One SIMD32 group per 256 values. The table stores the original BF16 bit
// patterns. The target widens to float, while the draft gathers bfloat.
template <typename T>
inline void muse_table_load(device const uint *tokens, device const uchar *table, device T *out,
                            constant GgufEmbedParams &p, uint g, uint lane) {
  uint perRow = p.hidden / 256;
  uint token = tokens[g / perRow];
  if (token >= p.vocabulary) token = 0;
  uint tile = token * perRow + g % perRow;
  device const uint *offsets = reinterpret_cast<device const uint *>(table + 16);
  device const uchar *src = table + 16 + 4 * (p.vocabulary * perRow) + tile * 352;
  uint tags = uint(src[256+lane]) | (uint(src[288+lane]) << 8) | (uint(src[320+lane]) << 16);
  uint n = popcount(tags & (tags >> 1) & (tags >> 2) & 0x249249u);
  uint pos = offsets[tile] + simd_prefix_exclusive_sum(n);
  for (uint i = lane; i < 256; i += 32) {
    uint code = tags & 7u;
    uchar high = (code == 7u) ? table[pos++] : table[code];
    ushort bits = ushort(src[i]) | (ushort(high) << 8);
    out[g * 256 + i] = T(as_type<bfloat>(bits));
    tags >>= 3;
  }
}

#define MUSE_TABLE_LOAD(Name, T) \
kernel void Name(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]], \
                 device T *out [[buffer(2)]], constant GgufEmbedParams &p [[buffer(3)]], \
                 uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) { \
  muse_table_load(tokens, table, out, p, g, lane); \
}
MUSE_TABLE_LOAD(muse_embed_bf16, bfloat)
MUSE_TABLE_LOAD(muse_embed_bf16_f32, float)
#undef MUSE_TABLE_LOAD
