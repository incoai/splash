#pragma once

// A DeepSeek-V4.1 decode step's indexer from its scores to its key lists in one
// dispatch (metal/abi/LatentIndexLists.h): the
// bits of LatentIndex::addTileScores, of addTileSelect of those scores and of
// LatentNorms::add of the lists. The threadgroup of a row's scores that arrives
// last selects the row's groups and lists its keys, so that neither waits for a
// dispatch of its own.
//
// addBeside runs them beside the layer's second query matrix, with the bits of Linear's own dispatch and of
// LatentRotation::addQuery: neither reads what the other writes, the scores wait for their keys where the matrix waits
// for bandwidth, and the matrix outlasts them at all but the longest contexts.

#include "metal/CommandGraph.hpp"
#include "metal/abi/LatentIndexLists.h"
#include "ops/BufferExtent.hpp"
#include "ops/LatentIndex.hpp"
#include "ops/LatentRotation.hpp"
#include "ops/Linear.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace splash::ops {

struct LatentIndexLists final {
  // LatentIndex::addTileScores' arguments; `highest`, scratch of the tiles' highest scores (fits); and `arrivals`, a
  // uint32 a row, zero before the dispatch and after it (LinearScratch::counters).
  struct Scores final {
    metal::MetalBuffer queries, weights;
    LatentIndex::PagedKeys keys;
    metal::MetalBuffer positions, scores;
    uint32_t groups = 0, columns = 0, ratio = 0;
    float weightScale = 0.0F;
    uint32_t rows = 0;
    LatentIndex::Filter filter{};
    metal::MetalBuffer highest, arrivals;
  };
  // The second query matrix of the lists' rows and what turns its queries of `width` values: their last `pairs` pairs,
  // none where 0.
  struct Matrix final {
    Linear::MatrixTile tile;
    metal::MetalBuffer input, output, frequencies;
    uint32_t width = 0, pairs = 0;
  };

  // Whether the kernels take rows of `columns` columns, with scratch of these sizes: other rows run the separate
  // dispatches.
  [[nodiscard]] static bool fits(uint32_t columns, uint32_t rows, const metal::MetalBuffer &highest,
                                 const metal::MetalBuffer &arrivals) noexcept {
    const uint32_t tiles = LatentIndex::tileColumns(columns) / LATENT_INDEX_TILE;
    return rows && tiles && tiles <= LATENT_LISTS_MOST_TILES &&
           highest.sizeBytes() >= uint64_t{rows} * grid(tiles, rows).highest_stride * sizeof(uint32_t) &&
           arrivals.sizeBytes() >= uint64_t{rows} * sizeof(uint32_t);
  }
  // Whether the matrix's tiles hold whole turned ends of its queries.
  [[nodiscard]] static constexpr bool turns(uint32_t width, uint32_t pairs) noexcept {
    return width && width % GGUF_COLUMN_COLUMNS == 0 && 2 * pairs <= width && 2 * pairs % GGUF_COLUMN_COLUMNS == 0;
  }

  static void add(metal::CommandGraph &graph, const Scores &s, const LatentNorms::KeyLists &lists,
                  uint32_t across = LATENT_LISTS_GROUPS) {
    const LatentListsParams params = checked(s, lists, across);
    graph.add("latent_index_lists", bindings(s, lists), params, {s.rows, params.groups, 1},
              {LATENT_LISTS_THREADS, 1, 1});
  }

  static void addBeside(metal::CommandGraph &graph, const Scores &s, const LatentNorms::KeyLists &lists,
                        const Matrix &matrix, uint32_t across = LATENT_LISTS_GROUPS) {
    const GgufColumnParams &m = matrix.tile.params;
    if (m.rows != s.rows || m.splits != 1 || !turns(matrix.width, matrix.pairs) || m.out_stride % matrix.width)
      throw std::invalid_argument("invalid matrix beside latent lists");
    requireBytes(matrix.frequencies, uint64_t{matrix.pairs} * sizeof(float), "latent list matrix frequencies");
    const LatentListsMatrixParams params{checked(s, lists, across), m, matrix.width, matrix.pairs};
    metal::BufferList buffers = bindings(s, lists);
    for (const metal::MetalBuffer *buffer : {&matrix.input, &matrix.tile.plane0, &matrix.tile.plane1,
                                             &matrix.tile.meta, &matrix.output, &matrix.frequencies})
      buffers.push_back(*buffer);
    graph.add("latent_index_lists_matrix", std::move(buffers), params,
              {s.rows * params.lists.groups + m.out_stride / GGUF_COLUMN_COLUMNS, 1, 1}, {LATENT_LISTS_THREADS, 1, 1});
    Linear::specializeMatrix(graph, m);
  }

private:
  static LatentListsGrid grid(uint32_t tiles, uint32_t rows, uint32_t across = LATENT_LISTS_GROUPS) noexcept {
    return latent_lists_grid(tiles, rows, across);
  }

  static LatentListsParams checked(const Scores &s, const LatentNorms::KeyLists &lists, uint32_t across) {
    constexpr uint32_t heads = LATENT_INDEX_MAX_HEADS;
    const LatentAttention::SplitKeys &keys = lists.keys;
    const uint32_t stride = LatentIndex::tileColumns(s.columns);
    const bool limited = static_cast<bool>(keys.limits), kept = static_cast<bool>(s.filter.kept);
    if (!fits(s.columns, s.rows, s.highest, s.arrivals) || !LatentIndex::tileRatio(s.ratio) || !s.keys.pageTable ||
        !s.keys.kv.extent_pages || lists.rows != s.rows || !lists.positions.sameView(s.positions) ||
        lists.selectedStride != LATENT_LISTS_SELECTED ||
        !keys.window || keys.ring < keys.window || lists.keyStride < uint64_t{keys.window} + LATENT_LISTS_SELECTED ||
        static_cast<bool>(s.filter.live) != limited || s.filter.block != (kept ? LATENT_INDEX_TILE : 0u) ||
        (kept && uint64_t{s.filter.listStride} * LATENT_INDEX_TILE < stride) ||
        s.filter.first > UINT32_MAX - (s.rows - 1) || !across)
      throw std::invalid_argument("invalid latent index lists");
    const uint64_t rows = s.rows;
    requireBytes(s.queries, rows * heads * LATENT_INDEX_DIM * sizeof(uint16_t), "latent list queries");
    requireBytes(s.weights, rows * heads * sizeof(float), "latent list weights");
    requireBytes(s.positions, rows * sizeof(uint32_t), "latent list positions");
    requireBytes(s.scores, rows * stride * sizeof(float), "latent list scores");
    requireBytes(lists.selected, rows * LATENT_LISTS_SELECTED * sizeof(uint32_t), "latent list groups");
    requireBytes(lists.indices, rows * lists.keyStride * sizeof(uint32_t), "latent list keys");
    requireBytes(lists.counts, rows * sizeof(uint32_t), "latent list counts");
    if (limited) requireBytes(keys.limits, (uint64_t{keys.lane} + 1) * sizeof(uint32_t), "latent list row limits");
    if (kept) requireBytes(s.filter.kept, rows * s.filter.listStride * sizeof(uint32_t), "latent list kept blocks");
    const LatentListsGrid spread = grid(stride / LATENT_INDEX_TILE, s.rows, across);
    return {{s.rows, heads, s.groups, stride, s.ratio, s.weightScale, s.keys.kv,
             {limited ? 1u : 0u, s.filter.first, s.filter.block, s.filter.listStride}},
            {s.rows, keys.window, keys.ring, LATENT_LISTS_SELECTED, lists.keyStride, keys.committed, 1, keys.ratio,
             limited ? 1u : 0u, keys.lane},
            spread.groups, spread.passes, spread.levels, spread.highest_stride};
  }

  // The buffers of latent_index_lists. The count a lane's filter and its key lists share is the lists' own, and a
  // buffer a step has none of the positions, unread but for their first word.
  static metal::BufferList bindings(const Scores &s, const LatentNorms::KeyLists &lists) {
    return {s.queries, s.weights, s.keys.pageTable, s.positions, s.scores,
            lists.keys.limits ? lists.keys.limits : s.positions, s.filter.kept ? s.filter.kept : s.positions, s.highest,
            lists.selected, lists.indices, lists.counts, s.arrivals};
  }
};

} // namespace splash::ops
