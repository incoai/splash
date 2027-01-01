#pragma once

// A decode step's indexer from its scores to its rows' key lists in one dispatch
// (kernels/shared/latent_index_lists.metal, and beside the second query matrix
// kernels/decode/latent_index_matrix.metal; ops/ LatentIndexLists.hpp): the bits of latent_index_scores_tiles, of the
// selection of its scores (kernels/shared/latent_index_tiles.metal) and of latent_decode_norms' key lists. The
// threadgroup of a row's scores that arrives last selects its groups and writes its keys.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/Gguf.h"
#include "metal/abi/LatentAttention.h"
#include "metal/abi/LatentIndex.h"
#include "metal/abi/LatentIndexTiles.h"

// A threadgroup of them, whose simdgroups score LATENT_INDEX_TILE columns at a time each and whose threads then select.
#define LATENT_LISTS_THREADS 256u
#define LATENT_LISTS_SIMDGROUPS (LATENT_LISTS_THREADS / 32u)
// The threadgroups a step's tiles spread over, one a core, before a simdgroup takes more tiles, and the most it takes,
// a lane each finding its keys.
#define LATENT_LISTS_GROUPS 80u
#define LATENT_LISTS_PASSES 32u
// The groups a row selects, LATENT_NORMS_SELECTED.
#define LATENT_LISTS_SELECTED 512u
// The tiles whose scores a thread of the selection holds. Of a longer row it selects tiles first, by the highest score
// of each: the best LATENT_LISTS_SELECTED tiles, the lower index first among equal ones, hold the best
// LATENT_LISTS_SELECTED scores in that same order. Of a row of more tiles than it holds it selects blocks of
// LATENT_INDEX_TILE tiles before.
#define LATENT_LISTS_HELD 3u
#define LATENT_LISTS_TILES (LATENT_LISTS_HELD * LATENT_LISTS_THREADS)

// How a step spreads rows of `tiles` tiles: the threadgroups of a row and the tiles a simdgroup takes, as few as keep
// all rows' threadgroups at `across`; whole blocks of tiles where the selection reads the blocks' highest scores
// (`levels` 2). highest_stride: LatentListsParams.
struct LatentListsGrid {
  uint32_t groups;
  uint32_t passes;
  uint32_t levels;
  uint32_t highest_stride;
};
inline LatentListsGrid latent_lists_grid(uint32_t tiles, uint32_t rows, uint32_t across) {
  LatentListsGrid grid;
  grid.levels = tiles <= LATENT_LISTS_TILES ? 0u : tiles <= LATENT_LISTS_TILES * LATENT_INDEX_TILE ? 1u : 2u;
  const uint32_t few = (across > rows ? across / rows : 1u) * LATENT_LISTS_SIMDGROUPS;
  grid.passes = (tiles + few - 1) / few;
  if (grid.levels > 1) grid.passes = (grid.passes + LATENT_INDEX_TILE - 1) / LATENT_INDEX_TILE * LATENT_INDEX_TILE;
  if (grid.passes > LATENT_LISTS_PASSES) grid.passes = LATENT_LISTS_PASSES;
  grid.groups = (tiles + grid.passes * LATENT_LISTS_SIMDGROUPS - 1) / (grid.passes * LATENT_LISTS_SIMDGROUPS);
  const uint32_t blocks = (tiles + LATENT_INDEX_TILE - 1) / LATENT_INDEX_TILE;
  grid.highest_stride = (blocks + (blocks + LATENT_INDEX_TILE - 1) / LATENT_INDEX_TILE) * LATENT_INDEX_TILE;
  return grid;
}
// The most tiles of a row the selection's levels take.
#define LATENT_LISTS_MOST_TILES (LATENT_LISTS_TILES * LATENT_INDEX_TILE * LATENT_INDEX_TILE)

struct LatentListsParams {
  // The scores', their stride whole tiles.
  struct LatentIndexParams scores;
  // latent_attention_keys' own, `selected` its rows' stride of groups. The filter's count is that of lane keys.lane
  // too.
  struct LatentAttentionKeysParams keys;
  // The threadgroups a row's tiles take, and the tiles a simdgroup takes.
  uint32_t groups;
  uint32_t passes;
  // The levels of tiles above the scores: 0, 1 or 2.
  uint32_t levels;
  // The highest scores a row's line holds room for, of its tiles padded to whole blocks, then of the blocks.
  uint32_t highest_stride;
};

static_assert(sizeof(LatentListsParams) == 104, "latent list parameters are 104 bytes on both sides");

// The same threadgroups before those of a matrix of `matrix.out_stride` columns of the same rows (gguf_matrix_a_m16,
// whole K), whose values are queries of `width` values: the last `pairs` pairs of each rotated as latent_query_rotate
// does, none where pairs is 0.
struct LatentListsMatrixParams {
  struct LatentListsParams lists;
  struct GgufColumnParams matrix;
  uint32_t width;
  uint32_t pairs;
};

static_assert(sizeof(LatentListsMatrixParams) == 136, "latent list matrix parameters are 136 bytes on both sides");
