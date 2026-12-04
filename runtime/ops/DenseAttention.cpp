#include "DenseAttention.hpp"

#include "metal/abi/DenseAttention.h"
#include "ops/BufferExtent.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace splash::ops {
namespace {

uint32_t roundUp(uint32_t value, uint32_t multiple) noexcept { return (value + multiple - 1) / multiple * multiple; }

// 功能：检查 64 维多头稠密注意力在长序列且查询缓冲具备完整 64 行对齐余量时是否启用 M=64,N=64 宽查询瓦片核。
//      当调用方按 paddedKeys（128 行对齐，如 DeepSeek41Vision / InklingVision）分配查询平面时，
//      93x93（8649 行）与 60x60（3600 行）均可安全零越界命中 M=64 瓦片，将 K/V 读取量减半。
// 参数：tensors 输入张量（校验 queries 头步幅与总字节数）；heads 头数；dimensions 头维度；rows 序列行数。
// 返回值：满足安全边界并启用时返回 true，否则回退标准 M=32,N=128 瓦片核。
bool useDenseAttention64M64(const DenseAttentionTensors &tensors, uint32_t heads, uint32_t dimensions,
                             uint32_t rows) noexcept {
  if (dimensions != 64u) return false;
  const uint32_t m64Rows = roundUp(rows, 64u);
  const uint64_t requiredLast =
      uint64_t{heads - 1} * tensors.queries.headStride + uint64_t{m64Rows - 1} * tensors.queries.rowStride + dimensions;
  if (uint64_t{tensors.queries.headStride} < uint64_t{m64Rows} * tensors.queries.rowStride ||
      tensors.queries.buffer.sizeBytes() < requiredLast * 2u) {
    return false;
  }
  const char *env = std::getenv("SPLASH_DS41_DENSE_ATTN_M64");
  if (env && env[0]) {
    const std::string_view v(env);
    return v != "0" && v != "off" && v != "false" && v != "OFF" && v != "FALSE";
  }
  return rows >= 2048u;
}

// The bytes of `tensor` the kernel reaches over `rows` rows of `width`
// dimensions of every head.
void requireTensor(const HeadTensor &tensor, uint32_t heads, uint32_t rows, uint32_t width, const char *what) {
  const uint64_t last = uint64_t{heads - 1} * tensor.headStride + uint64_t{rows - 1} * tensor.rowStride + width;
  requireBytes(tensor.buffer, last * 2, what);
}

} // namespace

uint32_t DenseAttention::paddedQueries(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_ROWS); }

uint32_t DenseAttention::paddedKeys(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_KEYS); }

void DenseAttention::add(metal::CommandGraph &graph, const DenseAttentionTensors &tensors, uint32_t heads,
                         uint32_t dimensions, uint32_t rows, float scale) {
  const uint32_t padded = splash_dense_attention_padded(dimensions);
  requireTensor(tensors.queries, heads, paddedQueries(rows), padded, "dense attention query");
  requireTensor(tensors.keys, heads, paddedKeys(rows), padded, "dense attention key");
  requireTensor(tensors.values, heads, paddedKeys(rows), dimensions, "dense attention value");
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
  if (useDenseAttention64M64(tensors, heads, dimensions, rows)) {
    graph.add("dense_attention_64_m64",
              {tensors.queries.buffer, tensors.keys.buffer, tensors.values.buffer, tensors.output.buffer}, params,
              {roundUp(rows, 64u) / 64u, heads, 1}, {256u, 1, 1});
    return;
  }
  graph.add("dense_attention_" + std::to_string(dimensions),
            {tensors.queries.buffer, tensors.keys.buffer, tensors.values.buffer, tensors.output.buffer}, params,
            {paddedQueries(rows) / SPLASH_DENSE_ATTENTION_ROWS, heads, 1}, {SPLASH_DENSE_ATTENTION_THREADS, 1, 1});
}

} // namespace splash::ops
