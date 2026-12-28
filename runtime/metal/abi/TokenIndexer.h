#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

#define TOKEN_INDEXER_DIMENSION 128u
#define TOKEN_INDEXER_HEADS 4u
#define TOKEN_INDEXER_EPSILON 1e-6f
#define TOKEN_INDEXER_SLOT_BITS 21u
// A page's keys are int8 [token][dimension], then a fp32 scale a token.
#define TOKEN_INDEXER_PAGE_BYTES (SPLASH_TARGET_KV_BLOCK_TOKENS * (TOKEN_INDEXER_DIMENSION + 4u))
// A row's projection: its raw key, fp32 [dimension], whose place its int8 query heads take, then a weight a head.
#define TOKEN_INDEXER_PROJECTED (TOKEN_INDEXER_DIMENSION + TOKEN_INDEXER_HEADS)
static_assert(TOKEN_INDEXER_HEADS == 4u, "the codes of a row's query heads take a fp32 key's bytes");
// A simdgroup scores this many rows at a time, a threadgroup that many of a sequence.
#define TOKEN_INDEXER_SCORE_ROWS 16u
#define TOKEN_INDEXER_GROUP_ROWS 64u
#define TOKEN_INDEXER_SCORE_THREADS 256u
#define TOKEN_INDEXER_SELECT_THREADS 512u
// Of up to so many tokens a row ranks every score, of more those past a bound that a token of every page gives.
#define TOKEN_INDEXER_DENSE_TOKENS 6144u
#define TOKEN_INDEXER_CANDIDATES 8192u
#define TOKEN_INDEXER_SAMPLED_PAGES (4u * TOKEN_INDEXER_CANDIDATES)

// What a selection holds of a row.
struct TokenIndexScores {
  float least;      // a score over it passes, and one that equals it
  uint32_t latest;  // up to this slot
  uint32_t passed;  // may be more than `candidates` holds
  uint32_t padding;
  uint32_t candidates[TOKEN_INDEXER_CANDIDATES][2];  // rank and slot, fp32 scores by slot or fp16 by sampled page
};
static_assert(sizeof(TokenIndexScores) == 16 + 8 * TOKEN_INDEXER_CANDIDATES,
              "a row's index scores are the same size on both sides");
static_assert(TOKEN_INDEXER_DENSE_TOKENS <= 2 * TOKEN_INDEXER_CANDIDATES &&
                  TOKEN_INDEXER_SAMPLED_PAGES <= 4 * TOKEN_INDEXER_CANDIDATES,
              "a row's scores fit its candidates");

// Sequence s is entry s of the layout, the index tables and first_position, its first row's slot.
struct TokenIndexerParams {
  uint32_t hidden;
  uint32_t selected;
  uint32_t selects;       // whether a row sees more than those: else the projection stores keys alone
  uint32_t index_offset;  // the layer's keys in every index entry's plane, in bytes
  uint32_t trees;         // the rows are lanes' trees, not chains
  uint32_t bounded;       // selects from the candidates
  uint32_t bounding;      // how many of the sampled tokens reach the bound
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(TokenIndexerParams) == 28 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "token indexer parameters are the same size on both sides");

struct TokenIndexCommitParams {
  uint32_t index_layer_bytes;
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(TokenIndexCommitParams) == 4 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "token index commit parameters are the same size on both sides");
