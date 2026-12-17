#include "ops/SparseSelect.hpp"

#include "ops/BufferExtent.hpp"

#include <stdexcept>

namespace splash::ops {

void SparseSelect::add(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                       uint32_t rows, SparseSelectParams p) {
  const uint64_t keys = uint64_t{p.first_position} + rows;
  if (!rows || !p.top_k || p.top_k > uint64_t{p.first_position} + 1 || keys > p.score_stride ||
      keys > UINT32_MAX - 255 || uint64_t{rows} * p.score_stride > UINT64_MAX / sizeof(float))
    throw std::invalid_argument("invalid sparse selection range");
  requireBytes(scores, rowBytes(rows, p.score_stride, keys, sizeof(float)), "sparse scores");
  requireBytes(positions, uint64_t{rows} * p.top_k * sizeof(uint32_t), "sparse positions");
  graph.add("sparse_select_tokens", {scores, positions}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
}

} // namespace splash::ops
