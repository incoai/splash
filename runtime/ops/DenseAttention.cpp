#include "DenseAttention.hpp"

#include "metal/abi/DenseAttention.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

uint32_t roundUp(uint32_t value, uint32_t multiple) noexcept { return (value + multiple - 1) / multiple * multiple; }

// The bytes of `tensor` the kernel reaches over `rows` rows of `width`
// dimensions of every head, of `elementBytes` each.
void requireTensor(const HeadTensor &tensor, uint32_t heads, uint32_t rows, uint32_t width, const char *what,
                   uint64_t elementBytes = 2) {
  const uint64_t last = uint64_t{heads - 1} * tensor.headStride + uint64_t{rows - 1} * tensor.rowStride + width;
  requireBytes(tensor.buffer, last * elementBytes, what);
}

} // namespace

uint32_t DenseAttention::paddedQueries(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_ROWS); }

uint32_t DenseAttention::paddedKeys(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_KEYS); }

void DenseAttention::add(metal::CommandGraph &graph, const DenseAttentionTensors &tensors, uint32_t heads,
                         uint32_t dimensions, uint32_t rows, float scale, bool fp32) {
  if (fp32 && dimensions != 72) throw std::invalid_argument("fp32 dense attention takes heads of 72 alone");
  const uint32_t padded = splash_dense_attention_padded(dimensions);
  const uint64_t bytes = fp32 ? 4 : 2;
  requireTensor(tensors.queries, heads, paddedQueries(rows), padded, "dense attention query", bytes);
  requireTensor(tensors.keys, heads, paddedKeys(rows), padded, "dense attention key", bytes);
  requireTensor(tensors.values, heads, paddedKeys(rows), dimensions, "dense attention value", bytes);
  requireTensor(tensors.output, heads, rows, dimensions, "dense attention output");
  const DenseAttentionParams params{rows,
                                    scale,
                                    tensors.queries.headStride,
                                    tensors.keys.headStride,
                                    tensors.values.headStride,
                                    tensors.output.headStride,
                                    tensors.queries.rowStride,
                                    tensors.keys.rowStride,
                                    tensors.values.rowStride,
                                    tensors.output.rowStride};
  graph.add("dense_attention_" + std::to_string(dimensions) + (fp32 ? "_f32" : ""),
            {tensors.queries.buffer, tensors.keys.buffer, tensors.values.buffer, tensors.output.buffer}, params,
            {paddedQueries(rows) / SPLASH_DENSE_ATTENTION_ROWS, heads, 1}, {SPLASH_DENSE_ATTENTION_THREADS, 1, 1});
}

} // namespace splash::ops
