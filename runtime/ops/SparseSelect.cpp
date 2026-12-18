#include "ops/SparseSelect.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>

namespace splash::ops {
namespace {

uint32_t selectShards(uint64_t keys, uint32_t rows, uint32_t topK, bool hasScratch) noexcept {
  if (!hasScratch || keys <= 8192 || topK > SPARSE_KEYS) return 1;
  const uint32_t perRowCap = std::max<uint32_t>(1u, 256u / rows);
  const uint32_t byLength = static_cast<uint32_t>(std::min<uint64_t>(SPARSE_SELECT_MAX_SHARDS, (keys + 4095) / 4096));
  return std::clamp<uint32_t>(std::min(byLength, perRowCap), 1u, SPARSE_SELECT_MAX_SHARDS);
}

uint32_t rowScratchBytes(uint32_t shards) noexcept {
  const uint64_t hists = uint64_t{shards} * SPARSE_SELECT_BINS * sizeof(uint32_t);
  const uint64_t cands = uint64_t{SPARSE_SELECT_MAX_CANDS} * 2u * sizeof(uint32_t);
  return static_cast<uint32_t>(SPARSE_SELECT_HEADER_BYTES + hists + cands);
}

} // namespace

uint64_t SparseSelect::scratchBytes(uint32_t rows, uint32_t topK) noexcept {
  (void)topK;
  if (!rows) return 0;
  const uint32_t maxShards = std::min<uint32_t>(SPARSE_SELECT_MAX_SHARDS, std::max<uint32_t>(1u, 256u / rows));
  const uint64_t fullBatch = uint64_t{rows} * rowScratchBytes(maxShards);
  const uint64_t smallBatch = uint64_t{std::min<uint32_t>(rows, 4u)} * rowScratchBytes(SPARSE_SELECT_MAX_SHARDS);
  return std::max(fullBatch, smallBatch);
}

void SparseSelect::add(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                       uint32_t rows, SparseSelectParams p, metal::MetalBuffer scratch) {
  const uint64_t keys = uint64_t{p.first_position} + rows;
  if (!rows || !p.top_k || p.top_k > uint64_t{p.first_position} + 1 || keys > p.score_stride ||
      keys > UINT32_MAX - 255 || uint64_t{rows} * p.score_stride > UINT64_MAX / sizeof(float))
    throw std::invalid_argument("invalid sparse selection range");
  requireBytes(scores, rowBytes(rows, p.score_stride, keys, sizeof(float)), "sparse scores");
  requireBytes(positions, uint64_t{rows} * p.top_k * sizeof(uint32_t), "sparse positions");
  const uint32_t shards = selectShards(keys, rows, p.top_k, static_cast<bool>(scratch));
  if (shards > 1) {
    p.shards = shards;
    p.row_scratch_bytes = rowScratchBytes(shards);
    requireBytes(scratch, uint64_t{rows} * p.row_scratch_bytes, "sparse selection scratch");
    graph.add("sparse_select_hist", {scores, scratch}, p, {shards, rows, 1}, {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_thresh", {scratch}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_refine_hist", {scores, scratch}, p, {shards, rows, 1}, {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_refine_thresh", {scratch}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_gather", {scores, positions, scratch}, p, {shards, rows, 1},
              {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_finalize", {scores, positions, scratch}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
    return;
  }
  p.shards = 1;
  p.row_scratch_bytes = 0;
  graph.add("sparse_select_tokens", {scores, positions}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
}

void SparseSelect::addBatch(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                            uint32_t rows, SparseBatchSelectParams p, metal::MetalBuffer scratch) {
  if (!rows || rows > SPARSE_MAX_BATCH_ROWS || !p.top_k || p.top_k > SPARSE_KEYS)
    throw std::invalid_argument("invalid batched sparse selection range");
  uint32_t maxKeys = 0;
  uint32_t maxDstRow = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    if (p.lengths[r] < p.top_k || p.lengths[r] > p.score_stride)
      throw std::invalid_argument("invalid batched sparse selection row length");
    maxKeys = std::max(maxKeys, p.lengths[r]);
    maxDstRow = std::max(maxDstRow, p.dst_rows[r]);
  }
  requireBytes(scores, uint64_t{rows} * p.score_stride * sizeof(float), "batched sparse scores");
  requireBytes(positions, uint64_t{maxDstRow + 1} * p.top_k * sizeof(uint32_t), "batched sparse positions");
  const uint32_t shards = selectShards(maxKeys, rows, p.top_k, static_cast<bool>(scratch));
  if (shards > 1) {
    p.shards = shards;
    p.row_scratch_bytes = rowScratchBytes(shards);
    requireBytes(scratch, uint64_t{rows} * p.row_scratch_bytes, "batched sparse selection scratch");
    graph.add("sparse_select_hist_batch", {scores, scratch}, p, {shards, rows, 1}, {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_thresh_batch", {scratch}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_refine_hist_batch", {scores, scratch}, p, {shards, rows, 1},
              {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_refine_thresh_batch", {scratch}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_gather_batch", {scores, positions, scratch}, p, {shards, rows, 1},
              {SPARSE_SELECT_THREADS, 1, 1});
    graph.add("sparse_select_finalize_batch", {scores, positions, scratch}, p, {rows, 1, 1},
              {SPARSE_SELECT_THREADS, 1, 1});
    return;
  }
  p.shards = 1;
  p.row_scratch_bytes = 0;
  graph.add("sparse_select_tokens_batch", {scores, positions}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
}

} // namespace splash::ops
