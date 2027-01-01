#include "ops/LatentIndex.hpp"

#include "ops/BufferExtent.hpp"
#include "ops/Weights.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace splash::ops {

namespace {

LatentFilterParams checkedFilter(const LatentIndex::Filter &filter, uint32_t rows, uint32_t columns) {
  if (filter.live) {
    requireBytes(filter.live, sizeof(uint32_t), "latent lane count");
    if (filter.first > UINT32_MAX - (rows - 1)) throw std::invalid_argument("invalid latent piece offset");
  }
  if (filter.kept) {
    if (!columns || !filter.block || uint64_t{filter.listStride} * filter.block < columns)
      throw std::invalid_argument("invalid latent candidate list");
    requireBytes(filter.kept, uint64_t{rows} * filter.listStride * sizeof(uint32_t), "latent candidate blocks");
  } else if (filter.block || filter.listStride) {
    throw std::invalid_argument("missing latent candidate list");
  }
  return {filter.live ? 1u : 0u, filter.first, filter.block, filter.listStride};
}

} // namespace

void LatentIndex::addCompress(metal::CommandGraph &graph, metal::MetalBuffer kv, metal::MetalBuffer gate,
                              metal::MetalBuffer out, uint32_t groups, uint32_t width, uint32_t ratio,
                              bool floatInput) {
  if (!groups || !width || !ratio || ratio > LATENT_COMPRESS_MAX_RATIO)
    throw std::invalid_argument("invalid latent compression shape");
  const uint64_t rows = uint64_t{groups} * ratio;
  const uint64_t element = floatInput ? sizeof(float) : sizeof(uint16_t);
  requireBytes(kv, rows * width * element, "latent compression latents");
  requireBytes(gate, rows * width * element, "latent compression gate");
  requireBytes(out, uint64_t{groups} * width * sizeof(float), "latent compression output");
  graph.add(floatInput ? "latent_compress_f32" : "latent_compress_bf16", {std::move(kv), std::move(gate),
                                                                          std::move(out)},
            LatentCompressParams{groups, width, ratio},
            {groups, (width + LATENT_INDEX_THREADS - 1) / LATENT_INDEX_THREADS, 1}, {LATENT_INDEX_THREADS, 1, 1});
}

void LatentIndex::addScores(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer weights,
                            metal::MetalBuffer keys, metal::MetalBuffer positions, metal::MetalBuffer scores,
                            uint32_t heads, uint32_t groups, uint32_t stride, uint32_t ratio, float weightScale,
                            uint32_t rows) {
  if (!rows || !heads || heads > LATENT_INDEX_MAX_HEADS || !stride || !ratio)
    throw std::invalid_argument("invalid latent index shape");
  requireBytes(q, uint64_t{rows} * heads * LATENT_INDEX_DIM * sizeof(uint16_t), "latent index queries");
  requireBytes(weights, uint64_t{rows} * heads * sizeof(float), "latent index weights");
  requireBytes(keys, uint64_t{groups} * LATENT_INDEX_DIM * sizeof(uint16_t), "latent index keys");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent index positions");
  requireBytes(scores, uint64_t{rows} * stride * sizeof(float), "latent index scores");
  graph.add("latent_index_scores",
            {std::move(q), std::move(weights), std::move(keys), std::move(positions), std::move(scores)},
            LatentIndexParams{rows, heads, groups, stride, ratio, weightScale, {}, {}},
            {rows, (stride + LATENT_INDEX_THREADS - 1) / LATENT_INDEX_THREADS, 1}, {LATENT_INDEX_THREADS, 1, 1});
}

void LatentIndex::addScores(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer weights,
                            PagedKeys keys, metal::MetalBuffer positions, metal::MetalBuffer scores, uint32_t heads,
                            uint32_t groups, uint32_t stride, uint32_t ratio, float weightScale, uint32_t rows,
                            Filter filter) {
  if (!rows || !heads || heads > LATENT_INDEX_MAX_HEADS || !stride || !ratio || !keys.pageTable ||
      !keys.kv.extent_pages)
    throw std::invalid_argument("invalid latent index shape");
  requireBytes(q, uint64_t{rows} * heads * LATENT_INDEX_DIM * sizeof(uint16_t), "latent index queries");
  requireBytes(weights, uint64_t{rows} * heads * sizeof(float), "latent index weights");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent index positions");
  requireBytes(scores, uint64_t{rows} * stride * sizeof(float), "latent index scores");
  const auto limits = checkedFilter(filter, rows, stride);
  // The kernel that reads the live count and the kept blocks, where there are any; a buffer of the pair not used takes
  // an input's place.
  const LatentIndexParams params{rows, heads, groups, stride, ratio, weightScale, keys.kv, limits};
  const metal::DispatchSize grid{rows, (stride + LATENT_INDEX_THREADS - 1) / LATENT_INDEX_THREADS, 1};
  if (filter.live || filter.kept)
    graph.add("latent_index_scores_paged_filtered",
              {std::move(q), std::move(weights), std::move(keys.pageTable), positions, std::move(scores),
               filter.live ? filter.live : positions, filter.kept ? filter.kept : positions},
              params, grid, {LATENT_INDEX_THREADS, 1, 1});
  else
    graph.add("latent_index_scores_paged",
              {std::move(q), std::move(weights), std::move(keys.pageTable), std::move(positions), std::move(scores)},
              params, grid, {LATENT_INDEX_THREADS, 1, 1});
}

void LatentIndex::addStore(metal::CommandGraph &graph, metal::MetalBuffer latents, metal::MetalBuffer indexKeys,
                           PagedKeys pages, uint32_t first, uint32_t groups, uint32_t ratio) {
  if (!groups || !ratio || !pages.pageTable || !pages.kv.extent_pages)
    throw std::invalid_argument("invalid latent store");
  requireBytes(latents, uint64_t{groups} * LATENT_STORE_WIDTH * sizeof(uint16_t), "latent store latents");
  requireBytes(indexKeys, uint64_t{groups} * LATENT_INDEX_DIM * sizeof(uint16_t), "latent store index keys");
  graph.add("latent_index_store", {std::move(latents), std::move(indexKeys), std::move(pages.pageTable)},
            LatentStoreParams{groups, first, ratio, pages.kv}, {groups, 1, 1}, {LATENT_STORE_WIDTH / 4, 1, 1});
}

void LatentIndex::addSelect(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer selected,
                            uint32_t count, uint32_t k, uint32_t stride, uint32_t outStride, uint32_t rows,
                            Filter filter) {
  if (!rows || !count || !k || count > stride || k > outStride) throw std::invalid_argument("invalid latent selection");
  requireBytes(scores, uint64_t{rows} * stride * sizeof(float), "latent selection scores");
  requireBytes(selected, uint64_t{rows} * outStride * sizeof(uint32_t), "latent selection output");
  const auto limits = checkedFilter(filter, rows, count);
  const LatentSelectParams params{rows, count, k, stride, outStride, limits};
  if (filter.live || filter.kept)
    graph.add("latent_index_select_filtered",
              {scores, std::move(selected), filter.live ? filter.live : scores, filter.kept ? filter.kept : scores},
              params, {rows, 1, 1}, {LATENT_INDEX_SELECT_THREADS, 1, 1});
  else
    graph.add("latent_index_select", {std::move(scores), std::move(selected)}, params, {rows, 1, 1},
              {LATENT_INDEX_SELECT_THREADS, 1, 1});
}

void LatentIndex::addBlocks(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                            metal::MetalBuffer blocks, uint32_t groups, uint32_t stride, uint32_t block, uint32_t ratio,
                            uint32_t rows, Filter filter) {
  if (!rows || !groups || groups > stride || !block || !ratio) throw std::invalid_argument("invalid latent blocks");
  const uint32_t count = (groups + block - 1) / block;
  requireBytes(scores, uint64_t{rows} * stride * sizeof(float), "latent block scores input");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent block positions");
  requireBytes(blocks, uint64_t{rows} * count * sizeof(float), "latent block scores");
  const auto limits = checkedFilter(filter, rows, 0);
  const LatentBlockParams params{rows, groups, stride, block, count, ratio, 0, limits.limited, limits.first};
  const metal::DispatchSize grid{rows, (count + LATENT_INDEX_THREADS - 1) / LATENT_INDEX_THREADS, 1};
  if (filter.live)
    graph.add("latent_index_blocks_filtered",
              {std::move(scores), std::move(positions), std::move(blocks), filter.live}, params, grid,
              {LATENT_INDEX_THREADS, 1, 1});
  else
    graph.add("latent_index_blocks", {std::move(scores), std::move(positions), std::move(blocks)}, params, grid,
              {LATENT_INDEX_THREADS, 1, 1});
}

void LatentIndex::addMask(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer kept,
                          uint32_t groups, uint32_t stride, uint32_t block, uint32_t listStride, uint32_t rows) {
  if (!rows || !groups || groups > stride || !block || !listStride) throw std::invalid_argument("invalid latent mask");
  requireBytes(scores, uint64_t{rows} * stride * sizeof(float), "latent masked scores");
  requireBytes(kept, uint64_t{rows} * listStride * sizeof(uint32_t), "latent kept blocks");
  const uint32_t count = (groups + block - 1) / block;
  graph.add("latent_index_mask", {std::move(scores), std::move(kept)},
            LatentBlockParams{rows, groups, stride, block, count, 1, listStride, 0, 0},
            {rows, (groups + LATENT_INDEX_THREADS - 1) / LATENT_INDEX_THREADS, 1}, {LATENT_INDEX_THREADS, 1, 1});
}

bool LatentIndex::takesQueries(const QuantizedSegment &query, const QuantizedSegment &weight, uint32_t heads,
                               uint32_t pairs) noexcept {
  const auto takes = [](const QuantizedSegment &s, uint32_t outputs) {
    return s.isFloat() && s.formatId == GGUF_FMT_BF16 && s.outputSize == outputs && s.inputSize &&
           s.inputSize % 64 == 0;
  };
  return heads && heads % LATENT_INDEX_QUERY_COLUMNS == 0 && 2 * pairs <= LATENT_INDEX_DIM &&
         takes(query, heads * LATENT_INDEX_DIM) && takes(weight, heads);
}

void LatentIndex::addQueries(metal::CommandGraph &graph, metal::MetalBuffer latents, const QuantizedSegment &query,
                             metal::MetalBuffer normalized, const QuantizedSegment &weight,
                             metal::MetalBuffer frequencies, metal::MetalBuffer positions, metal::MetalBuffer queries,
                             metal::MetalBuffer weights, uint32_t heads, uint32_t pairs, uint32_t rows) {
  if (!rows || !takesQueries(query, weight, heads, pairs)) throw std::invalid_argument("invalid latent index queries");
  requireBytes(latents, uint64_t{rows} * query.inputSize * sizeof(uint16_t), "latent query latents");
  requireBytes(query.plane0, uint64_t{query.outputSize} * query.inputSize * sizeof(uint16_t),
               "latent query projection");
  requireBytes(normalized, uint64_t{rows} * weight.inputSize * sizeof(uint16_t), "latent head weight input");
  requireBytes(weight.plane0, uint64_t{weight.outputSize} * weight.inputSize * sizeof(uint16_t),
               "latent head weight projection");
  requireBytes(frequencies, uint64_t{std::max(pairs, 1u)} * sizeof(float), "latent query frequencies");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent query positions");
  requireBytes(queries, uint64_t{rows} * query.outputSize * sizeof(uint16_t), "latent queries");
  requireBytes(weights, uint64_t{rows} * heads * sizeof(float), "latent head weights");
  graph.add("latent_index_queries",
            {std::move(latents), query.plane0, std::move(frequencies), std::move(positions), std::move(queries),
             std::move(normalized), weight.plane0, std::move(weights)},
            LatentIndexQueryParams{rows, heads, pairs, query.inputSize, weight.inputSize, {}},
            {(heads + query.outputSize) / LATENT_INDEX_QUERY_COLUMNS,
             (rows + LATENT_INDEX_QUERY_ROWS - 1) / LATENT_INDEX_QUERY_ROWS, 1},
            {LATENT_INDEX_QUERY_THREADS, 1, 1});
}

void LatentIndex::addTileScores(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer weights,
                                PagedKeys keys, metal::MetalBuffer positions, metal::MetalBuffer scores,
                                uint32_t groups, uint32_t columns, uint32_t ratio, float weightScale, uint32_t rows,
                                Filter filter) {
  constexpr uint32_t heads = LATENT_INDEX_MAX_HEADS;
  const uint32_t stride = tileColumns(columns), tiles = stride / LATENT_INDEX_TILE;
  if (!rows || !columns || stride < columns || !tileRatio(ratio) || !keys.pageTable ||
      !keys.kv.extent_pages || (filter.kept && filter.block != LATENT_INDEX_TILE))
    throw std::invalid_argument("invalid latent index tiles");
  requireBytes(q, uint64_t{rows} * heads * LATENT_INDEX_DIM * sizeof(uint16_t), "latent index queries");
  requireBytes(weights, uint64_t{rows} * heads * sizeof(float), "latent index weights");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent index positions");
  requireBytes(scores, uint64_t{rows} * stride * sizeof(float), "latent index scores");
  const auto limits = checkedFilter(filter, rows, stride);
  const bool kept = static_cast<bool>(filter.kept);
  graph.add(kept ? "latent_index_scores_tiles_kept" : "latent_index_scores_tiles",
            {std::move(q), std::move(weights), std::move(keys.pageTable), positions, std::move(scores),
             filter.live ? filter.live : positions, kept ? filter.kept : positions},
            LatentIndexParams{rows, heads, groups, stride, ratio, weightScale, keys.kv, limits},
            {rows, latent_index_tile_groups(tiles, rows, LATENT_INDEX_TILE_GROUPS), 1},
                {LATENT_INDEX_TILE_SIMDGROUPS * 32, 1, 1});
  // The sequence's length picks the form, which a start prepares of both.
  graph.alternate(kept ? "latent_index_scores_tiles" : "latent_index_scores_tiles_kept");
}

void LatentIndex::addTileBlocks(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                                metal::MetalBuffer blocks, uint32_t groups, uint32_t ratio, uint32_t rows,
                                Filter filter) {
  if (!rows || !groups || !ratio) throw std::invalid_argument("invalid latent block tiles");
  // latent_index_blocks writes -inf for the blocks past the last group.
  const uint32_t stride = tileColumns(groups), count = tileColumns(stride / LATENT_INDEX_TILE);
  requireBytes(scores, uint64_t{rows} * stride * sizeof(float), "latent block scores input");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent block positions");
  requireBytes(blocks, uint64_t{rows} * count * sizeof(float), "latent block scores");
  const auto limits = checkedFilter(filter, rows, 0);
  const LatentBlockParams params{rows,  groups, stride, LATENT_INDEX_TILE, count,
                                 ratio, 0,      limits.limited, limits.first};
  const metal::DispatchSize grid{rows, (count + LATENT_INDEX_THREADS - 1) / LATENT_INDEX_THREADS, 1};
  if (filter.live)
    graph.add("latent_index_blocks_filtered",
              {std::move(scores), std::move(positions), std::move(blocks), filter.live}, params, grid,
              {LATENT_INDEX_THREADS, 1, 1});
  else
    graph.add("latent_index_blocks", {std::move(scores), std::move(positions), std::move(blocks)}, params, grid,
              {LATENT_INDEX_THREADS, 1, 1});
}

void LatentIndex::addTileSelect(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer selected,
                                uint32_t columns, uint32_t k, uint32_t outStride, uint32_t rows, Filter filter) {
  const uint32_t stride = tileColumns(columns);
  if (!rows || !columns || stride < columns || !k || k > outStride ||
      (filter.kept && filter.block != LATENT_INDEX_TILE))
    throw std::invalid_argument("invalid latent tile selection");
  requireBytes(scores, uint64_t{rows} * stride * sizeof(float), "latent selection scores");
  requireBytes(selected, uint64_t{rows} * outStride * sizeof(uint32_t), "latent selection output");
  const auto limits = checkedFilter(filter, rows, stride);
  constexpr std::array<const char *, 3> names{"latent_index_select_held_8", "latent_index_select_held_16",
                                              "latent_index_select_rounds"};
  constexpr uint32_t threads = LATENT_INDEX_SELECT_THREADS;
  const size_t form = stride <= threads * LATENT_INDEX_SELECT_FEW    ? 0
                      : stride <= threads * LATENT_INDEX_SELECT_MORE ? 1
                                                                     : 2;
  graph.add(names[form],
            {scores, std::move(selected), filter.live ? filter.live : scores, filter.kept ? filter.kept : scores},
            LatentSelectParams{rows, stride, k, stride, outStride, limits}, {rows, 1, 1}, {threads, 1, 1});
  for (size_t other = 0; other < names.size(); ++other)
    if (other != form) graph.alternate(names[other]);
}

uint32_t LatentIndex::pieceRows(uint32_t groups, uint32_t rows) {
  if (!groups || !rows) throw std::invalid_argument("invalid latent index piece");
  return static_cast<uint32_t>(std::clamp<uint64_t>(kScoreBytes / (uint64_t{groups} * sizeof(float)), 1, rows));
}

uint64_t LatentIndex::blockBytes(uint32_t block, uint32_t rows) {
  if (!block || !rows) throw std::invalid_argument("invalid latent block scratch");
  // A piece's m rows of g groups hold m * g <= kScoreBytes / 4 scores, and
  // m * ceil(g / block) <= (m * g + m * (block - 1)) / block blocks: under
  // a block's share of the scores plus one a row.
  return kScoreBytes / block + uint64_t{rows} * sizeof(float);
}

} // namespace splash::ops
