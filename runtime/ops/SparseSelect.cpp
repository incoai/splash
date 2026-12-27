#include "ops/SparseSelect.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace splash::ops {
namespace {

static_assert(sizeof(SparseLiteFallbackWave) == 56u);
static_assert(sizeof(SparseLiteMetadata) == 4096u);
static_assert(SPARSE_LITETOPK_SAMPLES <= SPARSE_LITETOPK_MAX_CANDS * 2u);
static_assert(SPARSE_LITETOPK_SAMPLES % SPARSE_LITETOPK_TILE_KEYS == 0u);

uint32_t selectShards(uint64_t keys, uint32_t rows, uint32_t topK, bool hasScratch) noexcept {
  if (!hasScratch || keys <= 8192 || keys > SPARSE_SELECT_BITMAP_KEYS || topK > SPARSE_KEYS) return 1;
  const uint32_t perRowCap = std::max<uint32_t>(1u, 256u / rows);
  const uint32_t byLength = static_cast<uint32_t>(std::min<uint64_t>(SPARSE_SELECT_MAX_SHARDS, (keys + 4095) / 4096));
  return std::clamp<uint32_t>(std::min(byLength, perRowCap), 1u, SPARSE_SELECT_MAX_SHARDS);
}

uint32_t rowScratchBytes(uint32_t shards) noexcept {
  const uint64_t hists = uint64_t{shards} * SPARSE_SELECT_BINS * sizeof(uint32_t);
  const uint64_t cands = uint64_t{SPARSE_SELECT_MAX_CANDS} * 2u * sizeof(uint32_t);
  return static_cast<uint32_t>(SPARSE_SELECT_HEADER_BYTES + hists + cands);
}

template <class Params>
void addSharded(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                metal::MetalBuffer scratch, uint32_t rows, const Params &p) {
  constexpr bool batch = std::is_same_v<Params, SparseBatchSelectParams>;
  const metal::DispatchSize perShard{p.shards, rows, 1}, perRow{rows, 1, 1};
  const auto add = [&](const char *kernel, metal::BufferList buffers, metal::DispatchSize groups) {
    graph.add(kernel, std::move(buffers), p, groups, {SPARSE_SELECT_THREADS, 1, 1});
  };
  add(batch ? "sparse_select_hist_batch" : "sparse_select_hist", {scores, scratch}, perShard);
  add(batch ? "sparse_select_thresh_batch" : "sparse_select_thresh", {scratch}, perRow);
  add(batch ? "sparse_select_refine_hist_batch" : "sparse_select_refine_hist", {scores, scratch}, perShard);
  add(batch ? "sparse_select_refine_thresh_batch" : "sparse_select_refine_thresh", {scratch, scores}, perRow);
  add(batch ? "sparse_select_gather_batch" : "sparse_select_gather", {scores, positions, scratch}, perShard);
  add(batch ? "sparse_select_finalize_batch" : "sparse_select_finalize", {positions, scratch}, perRow);
}

} // namespace

uint64_t SparseSelect::scratchBytes(uint32_t rows, uint32_t topK) noexcept {
  (void)topK;
  // A smaller block (including an odd-sized tail) can have more shards per
  // row. Bound the two regions independently: at most 256 histograms total.
  const uint64_t shards = std::min<uint64_t>(uint64_t{rows} * SPARSE_SELECT_MAX_SHARDS, 256u);
  return uint64_t{rows} * rowScratchBytes(0) + shards * SPARSE_SELECT_BINS * sizeof(uint32_t);
}

uint64_t SparseSelect::liteScratchBytes(uint32_t rows, uint32_t fallbackCap, uint32_t topK) noexcept {
  const uint64_t candBytes = uint64_t{rows} * SPARSE_LITETOPK_MAX_CANDS * 2u * sizeof(uint32_t);
  const uint64_t fallbackBytes = scratchBytes(fallbackCap, topK);
  return sizeof(SparseLiteMetadata) + std::max(candBytes, fallbackBytes);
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
    addSharded(graph, scores, positions, scratch, rows, p);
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
    addSharded(graph, scores, positions, scratch, rows, p);
    return;
  }
  p.shards = 1;
  p.row_scratch_bytes = 0;
  graph.add("sparse_select_tokens_batch", {scores, positions}, p, {rows, 1, 1}, {SPARSE_SELECT_THREADS, 1, 1});
}

void SparseSelect::addLiteTopKAlternates(metal::CommandGraph &graph) {
  if (!graph.preparesAlternates()) return;
  graph.alternate("sparse_lite_sample");
  graph.alternate("sparse_lite_threshold");
  graph.alternate("sparse_lite_score_filter");
  graph.alternate("sparse_lite_select");
  graph.alternate("sparse_lite_fallback_plan");
  graph.alternate("sparse_lite_fallback_score");
  graph.alternate("sparse_select_hist_indirect");
  graph.alternate("sparse_select_thresh_indirect");
  graph.alternate("sparse_select_refine_hist_indirect");
  graph.alternate("sparse_select_refine_thresh_indirect");
  graph.alternate("sparse_select_gather_indirect");
  graph.alternate("sparse_select_finalize_indirect");
}

void SparseSelect::addLiteTopK(metal::MetalBackend &backend, metal::CommandGraph &graph, metal::MetalBuffer qCodes,
                               metal::MetalBuffer keys, metal::MetalBuffer keyScales, metal::MetalBuffer weights,
                               metal::MetalBuffer qScales, metal::MetalBuffer pages, metal::MetalBuffer scores,
                               metal::MetalBuffer positions, metal::MetalBuffer scratch, SparseLiteParams p) {
  const uint64_t endKeys = uint64_t{p.first_position} + p.rows;
  if (p.rows < SPARSE_LITETOPK_MIN_ROWS || p.rows > SPARSE_LITETOPK_MAX_ROWS || !p.top_k || p.top_k > SPARSE_KEYS ||
      p.top_k > uint64_t{p.first_position} + 1u || endKeys > p.score_stride || endKeys > SPARSE_SELECT_BITMAP_KEYS ||
      !p.fallback_cap || p.fallback_cap > p.rows)
    throw std::invalid_argument("invalid lite sparse selection range");
  const uint32_t numWaves = (p.rows + p.fallback_cap - 1u) / p.fallback_cap;
  if (numWaves > SPARSE_LITETOPK_MAX_WAVES)
    throw std::invalid_argument("invalid lite sparse selection fallback waves");
  if (!keys || !keyScales || !pages)
    throw std::invalid_argument("invalid lite sparse selection cache buffers");
  requireBytes(qCodes, uint64_t{p.rows} * SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, "lite sparse query codes");
  requireBytes(weights, uint64_t{p.rows} * SPARSE_INDEX_HEADS * 2u, "lite sparse weights");
  requireBytes(qScales, uint64_t{p.rows} * SPARSE_INDEX_HEADS * sizeof(float), "lite sparse query scales");
  requireBytes(scores, uint64_t{p.fallback_cap} * p.score_stride * sizeof(float), "lite sparse fallback scores");
  requireBytes(positions, uint64_t{p.rows} * p.top_k * sizeof(uint32_t), "lite sparse positions");
  const uint64_t needScratch = liteScratchBytes(p.rows, p.fallback_cap, p.top_k);
  requireBytes(scratch, needScratch, "lite sparse scratch");

  using Meta = SparseLiteMetadata;
  const auto thresholds = backend.view(scratch, offsetof(Meta, thresholds), sizeof(Meta::thresholds));
  const auto counts = backend.view(scratch, offsetof(Meta, counts), sizeof(Meta::counts));
  const auto fallbackRows = backend.view(scratch, offsetof(Meta, fallbackRows), sizeof(Meta::fallbackRows));
  const auto fallbackCount = backend.view(scratch, offsetof(Meta, fallbackCount), sizeof(Meta::fallbackCount));
  const auto waves = backend.view(scratch, offsetof(Meta, waves), sizeof(Meta::waves));
  const auto cands = backend.view(scratch, sizeof(Meta),
                                  uint64_t{p.rows} * SPARSE_LITETOPK_MAX_CANDS * 2u * sizeof(uint32_t));
  const auto fallbackScratch = backend.view(scratch, sizeof(Meta), scratchBytes(p.fallback_cap, p.top_k));

  // Stage 1: All rows sample the same prefix. The threshold pass consumes the
  // packed uint scores before the filter reuses cands for uint2 entries.
  constexpr metal::DispatchSize scoreThreads{SPARSE_LITETOPK_SCORE_THREADS, 1u, 1u};
  const uint32_t sampleGroups = (p.rows + SPARSE_LITETOPK_SAMPLE_ROWS - 1u) / SPARSE_LITETOPK_SAMPLE_ROWS;
  graph.add("sparse_lite_sample", {qCodes, keys, keyScales, weights, pages, qScales, cands}, p,
            {SPARSE_LITETOPK_SAMPLES / SPARSE_LITETOPK_TILE_KEYS, sampleGroups, 1u}, scoreThreads);
  graph.add("sparse_lite_threshold", {cands, thresholds, counts, fallbackCount}, p,
            {p.rows, 1u, 1u}, {SPARSE_SELECT_THREADS, 1u, 1u});

  // Stage 2: Reuse each key tile across the entire batch.
  const uint32_t keyTiles = static_cast<uint32_t>((endKeys + SPARSE_LITETOPK_TILE_KEYS - 1u) / SPARSE_LITETOPK_TILE_KEYS);
  graph.add("sparse_lite_score_filter",
            {qCodes, keys, keyScales, weights, pages, qScales, thresholds, counts, cands}, p,
            {keyTiles, 1u, 1u}, scoreThreads);

  // Stage 3: Exact in-TG radix Top-K + bitonic sort for valid rows; record underfill/overflow rows.
  graph.add("sparse_lite_select", {counts, cands, positions, fallbackCount, fallbackRows}, p,
            {p.rows, 1u, 1u}, {SPARSE_SELECT_THREADS, 1u, 1u});

  // Stage 4: Zero-sync GPU-indirect exact fallback for any underfilled/overflowed rows.
  graph.add("sparse_lite_fallback_plan", {fallbackCount, waves}, p, {1u, 1u, 1u}, {32u, 1u, 1u});
  const uint32_t maxFallbackShards = selectShards(endKeys, 1u, p.top_k, true);
  for (uint32_t w = 0; w < numWaves; ++w) {
    const uint64_t waveOff = offsetof(Meta, waves) + uint64_t{w} * sizeof(SparseLiteFallbackWave);
    const auto waveView = backend.view(scratch, waveOff, sizeof(SparseLiteFallbackWave));
    const metal::IndirectGrid scoreGrid{scratch, waveOff + offsetof(SparseLiteFallbackWave, score_grid)};
    const metal::IndirectGrid shardGrid{scratch, waveOff + offsetof(SparseLiteFallbackWave, shard_grid)};
    const metal::IndirectGrid rowGrid{scratch, waveOff + offsetof(SparseLiteFallbackWave, row_grid)};
    const metal::DispatchSize scoreBound{keyTiles, p.fallback_cap, 1u};
    const metal::DispatchSize shardBound{maxFallbackShards, p.fallback_cap, 1u};
    const metal::DispatchSize rowBound{p.fallback_cap, 1u, 1u};

    graph.add("sparse_lite_fallback_score",
              {qCodes, keys, keyScales, weights, scores, pages, qScales, fallbackRows, waveView}, p,
              scoreBound, scoreGrid, {128u, 1u, 1u});
    graph.add("sparse_select_hist_indirect", {scores, fallbackScratch, fallbackRows, waveView}, p,
              shardBound, shardGrid, {SPARSE_SELECT_THREADS, 1u, 1u});
    graph.add("sparse_select_thresh_indirect", {fallbackScratch, waveView}, p,
              rowBound, rowGrid, {SPARSE_SELECT_THREADS, 1u, 1u});
    graph.add("sparse_select_refine_hist_indirect", {scores, fallbackScratch, fallbackRows, waveView}, p,
              shardBound, shardGrid, {SPARSE_SELECT_THREADS, 1u, 1u});
    graph.add("sparse_select_refine_thresh_indirect", {fallbackScratch, scores, fallbackRows, waveView}, p,
              rowBound, rowGrid, {SPARSE_SELECT_THREADS, 1u, 1u});
    graph.add("sparse_select_gather_indirect", {scores, positions, fallbackScratch, fallbackRows, waveView}, p,
              shardBound, shardGrid, {SPARSE_SELECT_THREADS, 1u, 1u});
    graph.add("sparse_select_finalize_indirect", {positions, fallbackScratch, fallbackRows, waveView}, p,
              rowBound, rowGrid, {SPARSE_SELECT_THREADS, 1u, 1u});
  }
}

} // namespace splash::ops
