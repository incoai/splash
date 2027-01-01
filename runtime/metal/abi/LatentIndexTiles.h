#pragma once

// The indexer of a decode step's few rows (kernels/shared/latent_index_tiles.metal, ops::LatentIndex::addTileScores and
// addTileSelect): the scores and the selection of kernels/shared/latent_index.metal, bit for bit, spread over the GPU's
// cores with their loads in flight together. They take the parameters of metal/abi/LatentIndex.h.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The columns a simdgroup scores at a time, a candidate block's groups: a row's line of scores is whole tiles, -inf
// past its groups.
#define LATENT_INDEX_TILE 8u
// The simdgroups of a threadgroup, each with tiles of its own, and the most tiles one takes, a lane each finding its
// keys.
#define LATENT_INDEX_TILE_SIMDGROUPS 4u
#define LATENT_INDEX_TILE_PASSES 32u
// The threadgroups of a dispatch's rows together, one a core of the largest GPU: more of them only where a simdgroup
// would take more than LATENT_INDEX_TILE_PASSES tiles (latent_index_tile_groups).
#define LATENT_INDEX_TILE_GROUPS 80u
// The most compressed positions between two groups' keys: a tile's keys lie in one page.
#define LATENT_INDEX_TILE_RATIO 4u

#ifndef __METAL_VERSION__
// The threadgroups of each of `rows` rows of `tiles` tiles: `across` for all of them, or as many times that as leave no
// simdgroup more tiles than it can take. A core runs one threadgroup after the other, so its tiles in one threadgroup
// are faster than in several.
inline constexpr uint32_t latent_index_tile_groups(uint32_t tiles, uint32_t rows,
                                                   uint32_t across = LATENT_INDEX_TILE_GROUPS) {
  const uint64_t round = uint64_t{across} * LATENT_INDEX_TILE_SIMDGROUPS * LATENT_INDEX_TILE_PASSES;
  const uint64_t groups = across * ((uint64_t{tiles} * rows + round - 1) / round) / rows;
  const uint64_t simdgroups = (groups ? groups : 1) * LATENT_INDEX_TILE_SIMDGROUPS;
  const uint64_t wanted = (tiles + simdgroups - 1) / simdgroups;
  const uint64_t passes = wanted < LATENT_INDEX_TILE_PASSES ? wanted : LATENT_INDEX_TILE_PASSES;
  const uint64_t taken = passes * LATENT_INDEX_TILE_SIMDGROUPS;
  return uint32_t((tiles + taken - 1) / taken);
}
#endif

// The scores of a thread of a selection that stay in its registers, and of one that reads its row again in each pass
// (LATENT_INDEX_SELECT_THREADS threads).
#define LATENT_INDEX_SELECT_FEW 8u
#define LATENT_INDEX_SELECT_MORE 16u
#define LATENT_INDEX_SELECT_MANY 32u

// A step's index queries, rotated and rounded, and its heads' weights in one dispatch
// (kernels/shared/latent_index_queries.metal, addQueries): a threadgroup projects 32 columns of the one or the other
// for eight rows, a simdgroup eight columns of one of eight parts of K.
#define LATENT_INDEX_QUERY_COLUMNS 32u
#define LATENT_INDEX_QUERY_ROWS 8u
#define LATENT_INDEX_QUERY_THREADS 1024u
struct LatentIndexQueryParams {
  uint32_t rows;
  // Heads of LATENT_INDEX_DIM values each, whole LATENT_INDEX_QUERY_COLUMNS.
  uint32_t heads;
  // Pairs rotated at each head's end.
  uint32_t rope_pairs;
  // K of the queries' projection and of the weights', multiples of 64.
  uint32_t query_inputs;
  uint32_t weight_inputs;
  uint32_t reserved[3];
};

static_assert(sizeof(LatentIndexQueryParams) == 32,
              "latent index query parameters are 32 bytes on both sides");
