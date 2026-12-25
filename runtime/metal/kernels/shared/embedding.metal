#include "metal/abi/Gguf.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gguf_embedding_formats.h"

// Inlined, with the format's decode: the compiler otherwise keeps Q6_K's as a call.
template <class F, class T>
__attribute__((always_inline)) inline void gguf_embedding(device const uint *tokens, device const uchar *table,
                                                         device T *output, constant GgufEmbedParams &p, uint index) {
  const uint elements = p.rows * p.hidden; if (index >= elements) return;
  const uint row = index / p.hidden, dim = index % p.hidden;
  uint token = tokens[row]; token = token < p.vocabulary ? token : 0;
  device const uchar *block = table + (ulong(token) * (p.hidden / F::Weights) + dim / F::Weights) * F::Bytes;
  output[index] = T(F::decode(block, dim));
}

#define GGUF_GATHER(Name, F, T) \
  kernel void Name(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]], \
                   device T *output [[buffer(2)]], constant GgufEmbedParams &p [[buffer(3)]], \
                   uint index [[thread_position_in_grid]]) { \
    gguf_embedding<F>(tokens, table, output, p, index); \
  }
#define GGUF_EMBEDDING_FORMAT(f, F) GGUF_GATHER(gguf_embed_##f, F, bfloat) GGUF_GATHER(gguf_embed_f32_##f, F, float)
GGUF_EMBEDDING_FORMATS(GGUF_EMBEDDING_FORMAT)
GGUF_STORED_ONLY_EMBEDDING_FORMATS(GGUF_EMBEDDING_FORMAT)
#undef GGUF_EMBEDDING_FORMAT
#undef GGUF_GATHER

// Sets each lane's draft input rows after its anchor to the mask embedding: x a span of
// 256 columns, y the mask row, z the lane.
kernel void draft_mask_rows(
    device const bfloat *mask [[buffer(0)]],
    device bfloat *rows [[buffer(1)]],
    constant DraftMaskRowsParams &params [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  const uint column = group.x * 256 + thread_index;
  if (column >= params.width)
    return;
  rows[(ulong(group.z) * params.rows + 1 + group.y) * params.width + column] = mask[column];
}
