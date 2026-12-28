#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"

// Every row's K/V goes to its page slot before attention reads it, a decode step's to the slot of its row in the lane's
// block; acceptance moves the accepted path to the slots of its depths.

// The parts of a dense tile of `group` query heads per KV head, each of at most 64 fused rows, and of a decode lane's
// tile where chunks run in parts, each of a chunk part's 32.
static_assert(SPLASH_ATTENTION_TILE_ROWS == 8, "a tile's parts divide its eight rows");
#define SPLASH_ATTENTION_TILE_PARTS(group) ((group) <= 8u ? 1u : 2u)
#define SPLASH_ATTENTION_LANE_PARTS(group) (2u * SPLASH_ATTENTION_TILE_PARTS(group))

// X(kernel name suffix, KV heads, query heads per KV head, head dimension, window, output). A row reads only the
// `window` keys before it, or all of them when it is 0. The reduce's output is one of
//   GATED                each query head's gate follows its queries in a projection row
//   GATES_AFTER_QUERIES  the gates follow every query head's queries
//   SINKS                a learned sink is added for each query head; the kernel's name ends in _sinks
#define SPLASH_ATTENTION_LANE_GEOMETRIES(X)                \
  X(_kv2_g8, 2, 8, 256, 0, GATED)                          \
  X(_kv2_g16, 2, 16, 256, 0, GATED)                        \
  X(_kv4_g8_d128, 4, 8, 128, 0, SINKS)                     \
  X(_kv4_g8_d128_w512, 4, 8, 128, 512, SINKS)              \
  X(_kv2_g16_d128, 2, 16, 128, 0, GATES_AFTER_QUERIES)     \
  X(_kv2_g16_d128_w2047, 2, 16, 128, 2047, GATES_AFTER_QUERIES)
#define SPLASH_ATTENTION_DENSE_GEOMETRIES(X) X(, 4, 6, 256, 0, GATED) SPLASH_ATTENTION_LANE_GEOMETRIES(X)

// A chunk's fused rows, one for each query head of a KV head, run in parts of this many, a threadgroup each. The
// accelerator's products set the size.
#define SPLASH_ATTENTION_CHUNK_PART_ROWS 32u
#define SPLASH_ATTENTION_CHUNK_PARTS(rows, group) \
  (((rows) * (group) + SPLASH_ATTENTION_CHUNK_PART_ROWS - 1u) / SPLASH_ATTENTION_CHUNK_PART_ROWS)

// A mask's block b is bit b % 32 of word b / 32. A list's entries ascend: block << SPLASH_ATTENTION_BLOCK_ROW_BITS | a
// bit per row that attends it. A list of two rows has the blocks of both, then those of the first and the second alone.
#define SPLASH_ATTENTION_BLOCK_TOKENS 4u
#define SPLASH_SPARSE_PARTS 2u
#define SPLASH_ATTENTION_LIST_ROWS (SPLASH_ATTENTION_TILE_ROWS / SPLASH_SPARSE_PARTS)
static_assert(SPLASH_ATTENTION_TILE_ROWS % SPLASH_SPARSE_PARTS == 0, "a sparse tile's parts are whole rows");
#define SPLASH_ATTENTION_PAIR_ROWS 2u
#define SPLASH_ATTENTION_BLOCK_ROW_BITS SPLASH_ATTENTION_TILE_ROWS
// With fewer than SPLASH_SPARSE_SPLIT_BLOCKS entries a split moves more partials than K/V. A short list still spreads,
// in whole partition units, over SPLASH_SPARSE_MINIMUM_SPLITS, so that a lone lane does not leave the GPU idle.
#define SPLASH_SPARSE_PARTITION_BLOCKS 8u
#define SPLASH_SPARSE_SPLIT_BLOCKS 48u
#define SPLASH_SPARSE_MINIMUM_SPLITS 32u
inline uint32_t splash_sparse_list_splits(uint32_t entries) {
  const uint32_t units = (entries + SPLASH_SPARSE_PARTITION_BLOCKS - 1u) / SPLASH_SPARSE_PARTITION_BLOCKS;
  const uint32_t least = units < SPLASH_SPARSE_MINIMUM_SPLITS ? units : SPLASH_SPARSE_MINIMUM_SPLITS;
  const uint32_t full = (entries + SPLASH_SPARSE_SPLIT_BLOCKS - 1u) / SPLASH_SPARSE_SPLIT_BLOCKS;
  return full > least ? full : least;
}

static_assert(SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS / SPLASH_ATTENTION_BLOCK_TOKENS <
                  1u << (32 - SPLASH_ATTENTION_BLOCK_ROW_BITS),
              "A list entry's bits above its rows' hold any block");

// Where a listed block sits: its page in the locations' own page table, then its place there in the low bits.
// SPLASH_ATTENTION_PAGED means the tile's page table holds it.
#define SPLASH_ATTENTION_PAGED 0xffffffffu
#define SPLASH_ATTENTION_LOCATION_BLOCK_BITS 3u

static_assert(SPLASH_TARGET_KV_BLOCK_TOKENS / SPLASH_ATTENTION_BLOCK_TOKENS ==
                  1u << SPLASH_ATTENTION_LOCATION_BLOCK_BITS,
              "A location's low bits hold a block's place in its page");

// A sequence whose SplashLaneRows entry passes its bound or the command's rows holds none, and runs nothing.

// One list per `list_rows` rows, `stride` entries each, from list `list` on. Lists within row_bound but past the
// sequence's rows are written empty.
#define SPLASH_ATTENTION_BLOCK_LIST_THREADS 256u
struct SplashAttentionBlockListSequence {
  uint32_t sequence;
  uint32_t row_bound;
  uint32_t first_position;
  uint32_t list;
};

struct SplashAttentionBlockListParams {
  uint32_t mask_words;
  uint32_t stride;
  uint32_t sequences;
  uint32_t rows;
  uint32_t list_rows;  // SPLASH_ATTENTION_LIST_ROWS or SPLASH_ATTENTION_PAIR_ROWS
  SplashAttentionBlockListSequence sequence[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SplashAttentionBlockListParams) == 20 + 16 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Block list parameters are the same size on both sides");

// row_bound sizes everything the host lays out, so that the device may choose any rows within it. The queries are
// staged [KV head][row][query head in group][dimension].
struct SplashAttentionSequence {
  uint32_t committed_tokens;
  uint32_t row_bound;
  uint32_t layout_row;    // the first row it takes of its layout entry
  uint32_t stage_row;     // its first row in the staging
  uint32_t chunk_stride;  // rows between two KV heads in it
  uint32_t page_table_entries;
  uint32_t split_count;
  uint32_t first_tile;    // in the dispatch
  uint32_t first_slot;    // of its partials, a tile split each; a dense dispatch's are in SplashAttentionSplits
  uint32_t block_stride;  // entries per block list; 0 attends to every block
  uint32_t block_list;    // its first list; those of its later rows follow
};

static_assert(sizeof(SplashAttentionSequence) == 44,
              "Attention sequences are 44 bytes on both sides");

// Any one sequence has at most a prompt chunk's rows.
#define SPLASH_ATTENTION_DISPATCH_TILES (SPLASH_PREFILL_TOKEN_BUDGET / SPLASH_ATTENTION_TILE_ROWS)

// The most tile splits of a dense dispatch, and the most places of its list: splits times the parts of a tile.
#define SPLASH_ATTENTION_DISPATCH_SPLITS 256u
#define SPLASH_ATTENTION_LISTED_SPLITS 512u

// Place p is split index[p] of part part[p] of sequence sequence[p]. None may read nothing, because such a threadgroup
// still takes a place on the GPU. The GPU itself lists a decode step's.
struct SplashAttentionSplits {
  uint32_t threadgroups[3];  // the split's grid: every place's KV heads
  uint32_t first_slot[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t split_count[SPLASH_MAXIMUM_BATCH_WIDTH];  // words, because the kernels run slower on bytes
  uint16_t part[SPLASH_ATTENTION_LISTED_SPLITS];
  uint8_t sequence[SPLASH_ATTENTION_LISTED_SPLITS];
  uint8_t index[SPLASH_ATTENTION_LISTED_SPLITS];
};

static_assert(SPLASH_MAXIMUM_BATCH_WIDTH <= 256 && SPLASH_ATTENTION_MAXIMUM_SPLITS <= 256 &&
                  SPLASH_ATTENTION_DISPATCH_TILES * SPLASH_ATTENTION_LANE_PARTS(16u) <= 65536,
              "a place's sequence and split are bytes, and its part two");
static_assert(sizeof(SplashAttentionSplits) ==
                  12 + 8 * SPLASH_MAXIMUM_BATCH_WIDTH + 4 * SPLASH_ATTENTION_LISTED_SPLITS,
              "Attention splits are the same size on both sides");

// What the GPU picks a decode step's splits by: the costs of its tile or part, the step's shape and each lane's pages.
struct SplashAttentionTileCosts {
  uint32_t cores;
  uint32_t resident;  // threadgroups of the tile the cores keep at once
  uint32_t split_ns;
  uint32_t page_ns;
  uint32_t core_page_ns;
  uint32_t queue_pages;
};

struct SplashAttentionStepParams {
  SplashAttentionTileCosts tile;
  uint32_t lanes;
  uint32_t lane_cap;  // the most rows of a lane
  uint32_t rows;      // the most rows of the command
  uint32_t slots;     // tile splits the workspace holds
  uint32_t kv_heads;
  uint32_t parts;     // of a tile
  uint32_t pages[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SplashAttentionStepParams) == 48 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Attention step parameters are the same size on both sides");

// In tile order: sequence s is entry first_sequence + s of the command's layout and of its page tables. One `kv` serves
// the whole dispatch, because the GPU is slower to read one per sequence.
struct SplashAttentionParams {
  uint32_t sequences;
  uint32_t first_sequence;
  uint32_t rows;  // the command's packed rows
  // Nonzero: each sequence is a decode lane's tree of rows. A row's position is the anchor's plus its depth, and of the
  // block it attends only its ancestors and itself.
  uint32_t trees;
  // Nonzero: the reduce writes only each sequence's last row, as output row first_sequence + s.
  uint32_t last_rows;
  SplashKvLayer kv;
  SplashAttentionSequence sequence[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint8_t tile_sequence[SPLASH_ATTENTION_DISPATCH_TILES];
};

static_assert(SPLASH_MAXIMUM_BATCH_WIDTH <= 256, "a tile's sequence is a byte");
static_assert(sizeof(SplashAttentionParams) ==
                  28 + 44 * SPLASH_MAXIMUM_BATCH_WIDTH + SPLASH_ATTENTION_DISPATCH_TILES,
              "Attention parameters are the same size on both sides");

// Bounded by the bytes a dispatch binds inline.
#define SPLASH_ATTENTION_CHUNK_ENTRIES 896u
// A dense chunk's first_slot counts INT8 query codes of a part, this many to a slot of partials, of which it must be a
// multiple.
#define SPLASH_ATTENTION_CHUNK_CODE_SLOTS 4u
// Through block lists a part is one list's rows, and its splits share the list out in steps of this many blocks, for
// four rows a list, for pairs and for pairs on 8-bit queries. There first_slot counts partials.
#define SPLASH_ATTENTION_CHUNK_LIST_STEP 32u
#define SPLASH_ATTENTION_PAIR_LIST_STEP 64u
#define SPLASH_ATTENTION_INT8_LIST_STEP 128u
// The split runs every part's first split of each KV head, then the second ones, with no empty threadgroup among them,
// which would leave GPU cores idle.
struct SplashAttentionChunkParams {
  SplashAttentionParams attention;
  uint32_t sequence;     // the one a reduce combines
  uint32_t entry_shift;  // place_sequence holds an entry per 1 << entry_shift places
  uint32_t pass;
  uint32_t pass_pages;   // the last pass reads every page left
  uint32_t turns;        // of a rotated format, whose rows every split leaves to the reduce, which turns them back
  // Only a sequence of a single split takes more than one.
  uint8_t passes[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint8_t place_sequence[SPLASH_ATTENTION_CHUNK_ENTRIES];
};

static_assert(sizeof(SplashAttentionChunkParams) == sizeof(SplashAttentionParams) + 20 + SPLASH_MAXIMUM_BATCH_WIDTH +
                                                        SPLASH_ATTENTION_CHUNK_ENTRIES,
              "Chunk attention parameters are the same size on both sides");
static_assert(sizeof(SplashAttentionChunkParams) <= 4096, "a dispatch binds its parameters inline");

// In every layer region the row at depth k of a lane's path goes from the slot of its row in the block to slot
// committed_tokens + k.
struct SplashKvPathCommitParams {
  uint32_t extent_pages;
  uint32_t committed_tokens[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SplashKvPathCommitParams) == 4 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Path commit parameters are the same size on both sides");

// Expands a rotated format's pages to INT8's layout for a pass of a prompt chunk's parts. The stage starts with a page
// table of `table_bytes`; from the next page index's boundary on, page p of the history lies at p % stage_pages.
struct SplashKvExpandParams {
  SplashKvLayer pool;
  uint32_t first_page;
  uint32_t stage_pages;
  uint32_t table_bytes;
  uint32_t kv_heads;
  uint32_t head_dimension;
  uint32_t key_bits;
  uint32_t value_bits;
};

static_assert(sizeof(SplashKvExpandParams) == 36, "KV expand parameters are 36 bytes on both sides");

// Copies pages of one layer to a staging that holds that layer alone. Entries of SPLASH_KV_PAGE_ABSENT are left to the
// reads that fill them. The bytes are a page's of one tensor; scale_bytes is 0 for BF16.
struct SplashKvStageParams {
  SplashKvLayer pool;
  SplashKvLayer staged;
  uint32_t first_page;
  uint32_t data_bytes;
  uint32_t scale_bytes;
};

static_assert(sizeof(SplashKvStageParams) == 28,
              "KV stage parameters are 28 bytes on both sides");

// The same for a format whose keys and values differ in width.
struct SplashKvPlanesStageParams {
  SplashKvLayer pool;
  SplashKvLayer staged;
  uint32_t first_page;
  uint32_t key_bytes;
  uint32_t value_bytes;
  uint32_t scale_bytes;
};

static_assert(sizeof(SplashKvPlanesStageParams) == 32,
              "KV planes stage parameters are 32 bytes on both sides");
