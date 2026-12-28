#include "DenseAttention.hpp"

#include "metal/abi/DenseAttention.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <string>

namespace splash::ops {
namespace {

uint32_t roundUp(uint32_t value, uint32_t multiple) noexcept { return (value + multiple - 1) / multiple * multiple; }

void requireTensor(const HeadTensor &tensor, uint32_t heads, uint32_t rows, uint32_t width, const char *what) {
  const uint64_t last = uint64_t{heads - 1} * tensor.headStride + uint64_t{rows - 1} * tensor.rowStride + width;
  requireBytes(tensor.buffer, last * 2, what);
}

} // namespace

DenseAttention::DenseAttention(const DeviceCapabilities &device) noexcept
    : lanes_(KernelCalibration::of(device).matmulLanes == MatmulLanes::Quads),
      cachedHeads_(KernelCalibration::of(device).denseTile.cachedHeads) {}

uint32_t DenseAttention::paddedQueries(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_ROWS); }

uint32_t DenseAttention::paddedKeys(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_KEYS); }

void DenseAttention::add(metal::CommandGraph &graph, const DenseAttentionTensors &tensors, uint32_t heads,
                         uint32_t dimensions, uint32_t rows, float scale) const {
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
  const uint32_t tile = lanes_ ? SPLASH_DENSE_ATTENTION_LANE_ROWS : SPLASH_DENSE_ATTENTION_ROWS;
  const uint64_t headBytes = uint64_t{rows} * (padded + dimensions) * 2;
  const auto run = static_cast<uint32_t>(std::clamp<uint64_t>(cachedHeads_ / headBytes, 1, heads));
  for (uint32_t first = 0; first < heads; first += run) {
    const auto from = [&](const HeadTensor &tensor) { return tensor.buffer.from(uint64_t{first} * tensor.headStride * 2); };
    graph.add((lanes_ ? "dense_attention_lanes_" : "dense_attention_") + std::to_string(dimensions),
              {from(tensors.queries), from(tensors.keys), from(tensors.values), from(tensors.output)}, params,
              {roundUp(rows, tile) / tile, std::min(run, heads - first), 1},
              {lanes_ ? SPLASH_DENSE_ATTENTION_LANE_THREADS : splash_dense_attention_threads(dimensions), 1, 1});
  }
}

} // namespace splash::ops
