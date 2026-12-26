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

struct SavedFloat32Embedding {
  enum : uint { Weights = 1, Bytes = 4 };
  static float decode(device const uchar *block, uint) { return as_type<float>(gguf_u32(block, 0)); }
};

#define GGUF_GATHER(Name, F, T) \
  kernel void Name(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]], \
                   device T *output [[buffer(2)]], constant GgufEmbedParams &p [[buffer(3)]], \
                   uint index [[thread_position_in_grid]]) { \
    gguf_embedding<F>(tokens, table, output, p, index); \
  }
#define GGUF_EMBEDDING_FORMAT(f, F) GGUF_GATHER(gguf_embed_##f, F, bfloat) GGUF_GATHER(gguf_embed_f32_##f, F, float)
GGUF_EMBEDDING_FORMATS(GGUF_EMBEDDING_FORMAT)
GGUF_GATHER(gguf_embed_f32, SavedFloat32Embedding, bfloat)
GGUF_GATHER(gguf_embed_f32_f32, SavedFloat32Embedding, float)
#undef GGUF_EMBEDDING_FORMAT
#undef GGUF_GATHER

struct SavedEmbeddingParams {
  uint rows, vocabulary, hidden, count, first, indexed;
};
#define SAVED_EMBEDDING_KERNEL(name, F, T) \
kernel void name(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]], \
                 device T *output [[buffer(2)]], device const uint *indices [[buffer(3)]], \
                 constant SavedEmbeddingParams &p [[buffer(4)]], uint index [[thread_position_in_grid]]) { \
  if (index >= p.count * p.hidden) return; \
  const uint slot = index / p.hidden, dim = index % p.hidden; \
  const uint row = p.indexed ? indices[slot] - p.first : p.first + slot; \
  if (row >= p.rows) return; \
  uint token = tokens[row]; token = token < p.vocabulary ? token : 0; \
  device const uchar *block = table + (ulong(token) * (p.hidden / F::Weights) + dim / F::Weights) * F::Bytes; \
  output[ulong(row) * p.hidden + dim] = T(F::decode(block, dim)); \
}
#define SAVED_EMBEDDING_FORMAT(f, F) \
  SAVED_EMBEDDING_KERNEL(saved_embed_##f, F, bfloat) SAVED_EMBEDDING_KERNEL(saved_embed_f32_##f, F, float)
GGUF_EMBEDDING_FORMATS(SAVED_EMBEDDING_FORMAT)
SAVED_EMBEDDING_FORMAT(f32, SavedFloat32Embedding)
#undef SAVED_EMBEDDING_FORMAT
#undef SAVED_EMBEDDING_KERNEL

struct EmbeddingLoraParams { uint rows, vocab, width, rank, count, first, indexed, dora; };
template <class T>
inline void embedding_lora(device const uint *tokens, device const bfloat *tokenRows,
                           device const bfloat *columns, device T *output, device const uint *indices,
                           device const float *ratios, constant EmbeddingLoraParams &p, uint2 at) {
  if (at.x >= p.width || at.y >= p.count) return;
  const uint row = p.indexed ? indices[at.y] - p.first : p.first + at.y;
  if (row >= p.rows) return;
  uint token = tokens[row]; token = token < p.vocab ? token : 0;
  float sum = 0;
  for (uint r = 0; r < p.rank; ++r)
    sum += float(tokenRows[ulong(token) * p.rank + r]) * float(columns[ulong(at.x) * p.rank + r]);
  const ulong offset = ulong(row) * p.width + at.x;
  float value = float(output[offset]) + sum;
  output[offset] = T(p.dora ? value * ratios[at.x] : value);
}
#define EMBEDDING_LORA_KERNEL(name, T) \
kernel void name(device const uint *tokens [[buffer(0)]], device const bfloat *tokenRows [[buffer(1)]], \
                 device const bfloat *columns [[buffer(2)]], device T *output [[buffer(3)]], \
                 device const uint *indices [[buffer(4)]], device const float *ratios [[buffer(5)]], \
                 constant EmbeddingLoraParams &p [[buffer(6)]], uint2 at [[thread_position_in_grid]]) { \
  embedding_lora(tokens, tokenRows, columns, output, indices, ratios, p, at); \
}
EMBEDDING_LORA_KERNEL(embedding_lora_rows, bfloat)
EMBEDDING_LORA_KERNEL(embedding_lora_rows_f32, float)
#undef EMBEDDING_LORA_KERNEL

struct EmbeddingTokenParams { uint rows, width, tokenCount, count, first, indexed; };
#define EMBEDDING_TOKEN_KERNEL(name, T, S) \
kernel void name(device const uint *tokens [[buffer(0)]], device const uint *ids [[buffer(1)]], \
                 device const S *replacements [[buffer(2)]], device T *output [[buffer(3)]], \
                 device const uint *indices [[buffer(4)]], constant EmbeddingTokenParams &p [[buffer(5)]], \
                 uint slot [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], \
                 uint lanes [[threads_per_threadgroup]]) { \
  if (slot >= p.count) return; \
  const uint row = p.indexed ? indices[slot] - p.first : p.first + slot; \
  if (row >= p.rows) return; \
  const uint token = tokens[row]; \
  uint match = p.tokenCount; \
  for (uint i = lane; i < p.tokenCount; i += lanes) \
    if (ids[i] == token) { match = i; break; } \
  match = simd_min(match); \
  if (match < p.tokenCount) \
    for (uint dim = lane; dim < p.width; dim += lanes) \
      output[ulong(row) * p.width + dim] = T(replacements[ulong(match) * p.width + dim]); \
}
EMBEDDING_TOKEN_KERNEL(embedding_token_rows, bfloat, bfloat)
EMBEDDING_TOKEN_KERNEL(embedding_token_rows_f32, float, bfloat)
EMBEDDING_TOKEN_KERNEL(embedding_token_rows_f16, bfloat, half)
EMBEDDING_TOKEN_KERNEL(embedding_token_rows_f32_f16, float, half)
EMBEDDING_TOKEN_KERNEL(embedding_token_rows_f32_source, bfloat, float)
EMBEDDING_TOKEN_KERNEL(embedding_token_rows_f32_f32_source, float, float)
#undef EMBEDDING_TOKEN_KERNEL

struct EmbeddingDoraPartialParams { uint width, rank, first, count, part; };
template <class T>
inline void embedding_dora_part(device const T *base, device const bfloat *tokenRows, device const bfloat *columns,
                                device float *partials, constant EmbeddingDoraPartialParams &p, uint dim) {
  if (dim >= p.width) return;
  float total = 0;
  for (uint i = 0; i < p.count; ++i) {
    float value = float(base[ulong(i) * p.width + dim]);
    for (uint r = 0; r < p.rank; ++r)
      value += float(tokenRows[ulong(p.first + i) * p.rank + r]) * float(columns[ulong(dim) * p.rank + r]);
    total += value * value;
  }
  partials[ulong(p.part) * p.width + dim] = total;
}
#define EMBEDDING_DORA_PARTIAL_KERNEL(name, T) \
kernel void name(device const T *base [[buffer(0)]], device const bfloat *tokenRows [[buffer(1)]], \
                 device const bfloat *columns [[buffer(2)]], device float *partials [[buffer(3)]], \
                 constant EmbeddingDoraPartialParams &p [[buffer(4)]], uint dim [[thread_position_in_grid]]) { \
  embedding_dora_part(base, tokenRows, columns, partials, p, dim); \
}
EMBEDDING_DORA_PARTIAL_KERNEL(embedding_dora_partial, bfloat)
EMBEDDING_DORA_PARTIAL_KERNEL(embedding_dora_partial_f32, float)
#undef EMBEDDING_DORA_PARTIAL_KERNEL
struct EmbeddingDoraFinishParams { uint width, chunks; };
kernel void embedding_dora_finish(device const float *partials [[buffer(0)]], device float *ratios [[buffer(1)]],
                                  constant EmbeddingDoraFinishParams &p [[buffer(2)]],
                                  uint dim [[thread_position_in_grid]]) {
  if (dim >= p.width) return;
  float total = 0;
  for (uint i = 0; i < p.chunks; ++i) total += partials[ulong(i) * p.width + dim];
  ratios[dim] /= sqrt(total);
}

// Each lane's mask rows of its draft input, rows 1 to SPLASH_DRAFT_QUERY_ROWS - 1 (the
// rows after its anchor), set to the mask embedding the draft's checkpoint ships
// (ops/Embedding.cpp addDraftMaskRows): x a span of 256 columns, y the mask row, z the lane.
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
