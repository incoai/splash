#pragma once

#include "metal/abi/PagedAttention.h"

// The query heads share one K/V head of this many dimensions.
#define TOKEN_ATTENTION_HEAD_DIMENSION 256u
#define TOKEN_ATTENTION_QUERY_HEADS 16u
// A decode row's tokens run in parts of this many in the order it sees them, whatever the step.
#define TOKEN_ATTENTION_PART_TOKENS 128u
#define TOKEN_ATTENTION_PARTS 16u
#define TOKEN_ATTENTION_THREADS 256u

// Sequence s is entry s of the layout, the page tables and first_position, its first row's slot. A row that sees more
// than `selected` tokens attends those of its list. A decode step's partials hold `parts` parts a row.
struct TokenAttentionParams {
  SplashKvLayer kv;
  uint32_t selected;
  uint32_t parts;
  uint32_t writes_table;
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(TokenAttentionParams) == 20 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "token attention parameters are the same size on both sides");
