#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/kv_packed.h"
#include "metal/kernels/common/kv_q4.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// Paged attention over INT8, BF16, packed Q4 or a rotated format's KV. INT8
// has one fp32 scale per (token, KV head); BF16 reads the stored values
// directly. Q4 expands to BF16 on the way to the matrix products. A rotated
// format (kv_paging.h SplashKvPlanes) has INT8's scales over INT8 codes or
// 4-bit ones, which each page expands to int8 levels in threadgroup memory
// (kv_packed.h), so that it runs INT8's arithmetic; its queries come rotated
// as its keys are, so the scores are the unrotated heads'. The preceding
// store writes each row's K/V to its row's slot: a prompt row's is final, a
// decode tree row's is its own row of the block, whose accepted path a commit
// moves to the slots of its depths; committed_tokens controls visibility,
// and the next command overwrites a decode step's rejected rows.
//
// A threadgroup owns one KV head, query tile (or a part of one,
// splash_attention_tile_part) and history split. It processes the GQA group
// as M = rows x query heads per KV head, at most 64, of HeadDim dimensions
// each, the head dimension a kernel is compiled for. Each split writes fp32
// partials and statistics for a fixed-order reduce.
//
// A kernel compiled with a Window attends, for a row at position p, only the
// keys p - Window to p (Window + 1 with its own; a sliding-window layer's),
// and a reduce given a layer's learned sinks adds one per query head
// (splash_attention_combine_splits). Window 0 and no sinks is plain causal
// attention over the whole history.
//
// Every dense attention dispatch's tiles share this page loop.
constant uint SplashAttentionMaximumSplits = SPLASH_ATTENTION_MAXIMUM_SPLITS;
constant uint SplashAttentionTileRows = SPLASH_ATTENTION_TILE_ROWS;

// A sequence's tiles run while its rows and splits are within bounds
// (attention_sequence.h).
inline bool splash_attention_contract_valid(constant SplashAttentionParams &params,
                                            constant SplashAttentionSequence &s) {
  return splash_attention_rows_valid(params, s) && s.split_count > 0 && s.split_count <= SplashAttentionMaximumSplits;
}

// The query tile a threadgroup owns, of one KV head: the offset of its fused
// rows in the queries and the output, the position of its first row, its
// active rows, its history splits and the partial slot of its first split.
// A sequence's tile t holds its rows (`rows`, its layout entry's,
// attention_sequence.h) from t SplashAttentionTileRows on; a tile whose
// sequence fails the contract, or past its rows (a spare slot of its bound),
// is inactive. Split and reduce entries, dense and sparse, take their tiles
// from here, so they agree on every offset.
struct SplashAttentionTile {
  ulong offset;
  ulong first_slot;
  uint first_position;
  uint active_rows;
  uint splits;
  bool active;
};

// Its sequence's splits and their first slot are `splits` and `first_slot`, a
// dense dispatch's (SplashAttentionSplits), or with neither given the
// sequence's own.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim>
inline SplashAttentionTile splash_attention_tile(constant SplashAttentionParams &params,
                                                 constant SplashAttentionSequence &sequence, SplashAttentionRows rows,
                                                 uint kv_head, uint tile, uint first_slot, uint splits) {
  const uint start = tile * SplashAttentionTileRows;
  if (!splash_attention_rows_valid(params, sequence) || !splits || splits > SplashAttentionMaximumSplits ||
      kv_head >= KVHeads || start >= rows.rows)
    return {};
  return {(ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + start) * QueryHeadsPerKVHead *
              HeadDim,
          ulong(first_slot) + (ulong(tile) * KVHeads + kv_head) * splits,
          sequence.committed_tokens + start, min(SplashAttentionTileRows, rows.rows - start),
          splits, true};
}

template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim>
inline SplashAttentionTile splash_attention_tile(constant SplashAttentionParams &params,
                                                 constant SplashAttentionSequence &sequence, SplashAttentionRows rows,
                                                 uint kv_head, uint tile) {
  return splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(params, sequence, rows, kv_head, tile,
                                                                      sequence.first_slot, sequence.split_count);
}

// Part `part` of a tile run as Parts parts of RowsPerTile / Parts rows each
// (SPLASH_ATTENTION_TILE_PARTS: at most 64 fused rows each, the 256-thread page
// loop's), each a threadgroup of the split over the same pages. A part is a
// tile of its own rows: their queries and output, positions and active rows,
// and partial slots of its own, slot_stride (the slot splits of each of the
// tile's slots) apart. A part past the tile's active rows is inactive. One
// part is the tile.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint Parts, uint HeadDim>
inline SplashAttentionTile splash_attention_tile_part(SplashAttentionTile tile, uint part,
                                                      uint slot_stride) {
  static_assert(Parts > 0 && RowsPerTile % Parts == 0, "parts of whole rows");
  constexpr uint Rows = RowsPerTile / Parts;
  const uint first = part * Rows;
  if (!tile.active || first >= tile.active_rows)
    return {};
  return {tile.offset + ulong(first) * QueryHeadsPerKVHead * HeadDim,
          tile.first_slot * Parts + ulong(part) * slot_stride, tile.first_position + first,
          min(Rows, tile.active_rows - first), tile.splits, true};
}

// A tile of a decode lane's block as a tree (SplashAttentionParams::trees):
// the place in its tree of the tile's first row, and the slot of the block's
// anchor, from which the block's rows' K/V sit at the slots of their rows.
// A prompt's tile has none (null rows) and attends causally.
struct SplashAttentionTree {
  device const SplashTreeRow *rows;
  uint anchor;
};

// The tree of a sequence's tile whose first row is at `first_position`, of
// the command's tree rows (a row each of its packed rows).
inline SplashAttentionTree splash_attention_tree(constant SplashAttentionParams &params,
                                                 constant SplashAttentionSequence &sequence, SplashAttentionRows rows,
                                                 device const SplashTreeRow *tree, uint first_position) {
  if (!params.trees)
    return {nullptr, 0};
  return {tree + rows.first + (first_position - sequence.committed_tokens), sequence.committed_tokens};
}

// The position a tile's window starts from: its first row's, or a tree's
// anchor's, since a tree row's depth may be less than its row.
inline uint splash_attention_window_position(bool tree, uint anchor, uint first_position) {
  return tree ? anchor : first_position;
}

// Split and reduce derive the same balanced partition of each query tile's
// visible pages (splash_attention_first_page on). Causal and window masking
// remain per query row inside each split.
inline uint splash_attention_pages(uint visible_tokens) {
  return (visible_tokens + SplashKvPageTokens - 1) / SplashKvPageTokens;
}

inline uint splash_attention_pages_per_split(uint pages, uint splits) {
  return (pages + splits - 1) / splits;
}

// The first key a row at `position` attends: Window keys before it, or with
// no window (0) the history's first.
template <uint Window> inline uint splash_attention_window_start(uint position) {
  return Window && position > Window ? position - Window : 0;
}

// The first page a tile whose window position (splash_attention_window_position)
// is first_position reads: that position's window start's, the tile's rows
// starting their windows on it or after it and masking the keys before them.
// Its pages end with its last row's (splash_attention_pages), and with no
// window begin at page 0.
template <uint Window> inline uint splash_attention_first_page(uint first_position) {
  return splash_attention_window_start<Window>(first_position) / SplashKvPageTokens;
}

// The scale of a head's scores, 1/sqrt(HeadDim), as the literal of each head
// dimension the kernels are compiled for.
template <uint HeadDim> constexpr float splash_attention_scale() {
  static_assert(HeadDim == 128 || HeadDim == 256, "a score scale for each compiled head dimension");
  return HeadDim == 256 ? 0.0625f : 0.08838834764831845f;
}

// The pages [begin, end) that every row of a tile sees wholly, so that their
// softmax tests no token: from the first page at or past the window start of
// the tile's last row (every row's window starts at or before it), to the
// page holding the tile's first row, below which every row sees every key, or
// a tree's anchor, from which a block's rows are masked by path (a lane's
// second tile starts past its anchor). FlashInfer's prefill masks only its
// iterations from mask_iteration on, and llama.cpp's fa_tensor.metal skips
// the mask of blocks it classed unmasked. Measured on an M5 Pro with 16 GPU
// cores (attention-sweep, INT8 KV, 32K and 98K): the 35B's split 1.4-3.9%
// faster in prefill and verify, the 27B's prefill 2.3% and its 16-row lanes'
// verify 0.7-1.5%; output bits unchanged.
struct SplashAttentionWholePages {
  uint begin;
  uint end;
};

template <uint Window>
inline SplashAttentionWholePages splash_attention_whole_pages(uint first_position, uint active_rows, bool tree,
                                                              uint anchor) {
  constexpr uint N = SplashKvPageTokens;
  const uint last_start = splash_attention_window_start<Window>(first_position + active_rows - 1);
  return {(last_start + N - 1) / N, (tree ? anchor : first_position) / N};
}

// The threadgroup tiles a page loop expands a page's packed keys and values
// into (splash_paged_attention_tile): N x HeadDim int8 levels for each plane
// of 4-bit codes, two values a byte (kv_paging.h splash_kv_grouped);
// none, a null tile, for one the matmuls read in place.
template <typename CacheElement, uint HeadDim> struct SplashKvTiles {
  static constexpr constant uint Bytes = SPLASH_TARGET_KV_BLOCK_TOKENS * HeadDim;
  static constexpr constant uint Keys = splash_kv_grouped<CacheElement, false>() ? 1 : 0;
  static constexpr constant uint Values = splash_kv_grouped<CacheElement, true>() ? 1 : 0;
  static constexpr constant uint Size = Keys + Values ? (Keys + Values) * Bytes : 16;
};
// A tile of SPLASH_KV_TILES by its index (0 keys, 1 values), of the tiles a
// page loop takes (none for a format whose planes the matmuls read in place).
template <uint Index>
inline threadgroup char *splash_kv_tile(threadgroup char *key_tile, threadgroup char *value_tile) {
  return Index == 0 ? key_tile : value_tile;
}
// The plane a page loop's matmul reads: `plane` in place, or Packed, its
// tile Index of `tiles` (SPLASH_KV_TILES), which a page expands it into.
template <bool Packed, uint Index, typename T, class... KvTiles>
inline auto splash_kv_read_plane(device T *plane, KvTiles... tiles) {
  if constexpr (Packed)
    return reinterpret_cast<threadgroup int8_t *>(splash_kv_tile<Index>(tiles...));
  else
    return plane;
}
#define SPLASH_KV_TILES(CacheElement, HeadDim)                                                              \
  alignas(16) threadgroup char kv_tiles[SplashKvTiles<CacheElement, HeadDim>::Size];                        \
  threadgroup char *key_tile = SplashKvTiles<CacheElement, HeadDim>::Keys ? kv_tiles : nullptr;            \
  threadgroup char *value_tile = SplashKvTiles<CacheElement, HeadDim>::Values                               \
                                     ? kv_tiles + SplashKvTiles<CacheElement, HeadDim>::Keys *              \
                                                      SplashKvTiles<CacheElement, HeadDim>::Bytes           \
                                     : nullptr;
// A kernel's tiles by its CacheElement (SPLASH_KV_TILES_<CacheElement>), and
// the arguments that pass them on (SPLASH_KV_TILE_ARGS_<CacheElement>, a
// phase's last): none for a format whose planes the matmuls read in place,
// so that its phases take the arguments they took before the rotated formats.
#define SPLASH_KV_TILES_int8_t(HeadDim)
#define SPLASH_KV_TILES_bfloat(HeadDim)
#define SPLASH_KV_TILES_SplashKvR8(HeadDim)
#define SPLASH_KV_TILES_SplashKvRK8V4(HeadDim) SPLASH_KV_TILES(SplashKvRK8V4, HeadDim)
#define SPLASH_KV_TILES_SplashKvR4(HeadDim) SPLASH_KV_TILES(SplashKvR4, HeadDim)
#define SPLASH_KV_TILE_ARGS_int8_t
#define SPLASH_KV_TILE_ARGS_bfloat
#define SPLASH_KV_TILE_ARGS_SplashKvR8
#define SPLASH_KV_TILE_ARGS_SplashKvRK8V4 , key_tile, value_tile
#define SPLASH_KV_TILE_ARGS_SplashKvR4 , key_tile, value_tile
#define SPLASH_KV_TILES_SplashKvQ4(HeadDim)
#define SPLASH_KV_TILE_ARGS_SplashKvQ4

// The lanes of one fused row in the page loop: the softmax's, eight of a
// page's tokens each, and the query quantization's, so that each lane holds
// its own row's query scale.
constant uint SplashAttentionLanesPerRow = 4;

// One Page32 block of one tile: key-scaled scores (fp32, or the int32
// products of INT8 queries) times score_scale, the row's, become value-scaled
// bf16 probabilities and the row statistics advance. Four lanes own one
// fused row, eight consecutive tokens each, so the row maximum and sum are
// two xor shuffles instead of a 32-lane reduction per row and the eight bf16
// probabilities leave as one 16-byte store. Threads past 4 x FusedRows
// (kv4_g6: simdgroups 6 and 7) only take part in the caller's barriers.
// The float4 loads need 16-byte aligned slabs (alignas in the entries) and
// the page's 32 key and value scales as float4 vectors, in device memory
// (splash_q8_scale_index is a multiple of 32 floats and every region of an
// extent starts 64 KiB-aligned).
// Rows whose running maximum grew atomically set the shared boolean rescale
// flag. Existing threadgroup barriers separate reset, concurrent set, and
// read; relaxed atomics make the same-value writes safe without changing
// arithmetic.
// A tree's row (SplashAttentionTree) attends the history of its position's
// window, its position the anchor's plus its `depth`, and of the block's
// rows those its `ancestors` hold, itself among them; only a page that
// holds rows of the block tests them.
// Masked false is a page every row of the tile sees wholly
// (splash_attention_whole_pages): its tokens are all seen, untested.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint Window, bool Quantized, bool Masked, typename Score>
inline void splash_attention_page_softmax(
    threadgroup const Score *scores, float score_scale, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    device const float4 *key_scales, device const float4 *value_scales,
    uint token_start,
    uint visible_tokens, uint committed_tokens, uint active_rows,
    bool tree, uint anchor, uint ancestors, uint depth,
    uint thread_index) {
  constexpr uint N = SplashKvPageTokens;
  constexpr uint FusedRows = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = SplashAttentionLanesPerRow;
  static_assert(N == LanesPerRow * TokensPerLane, "four lanes of eight tokens span one page");
  static_assert(LanesPerRow * FusedRows <= 256,
                "one softmax lane per thread of the 256-thread tile");
  if (thread_index >= LanesPerRow * FusedRows)
    return;
  const uint fused_row = thread_index / LanesPerRow;
  const uint column = thread_index % LanesPerRow * TokensPerLane;
  bool seen[TokensPerLane];
  if constexpr (Masked) {
    const uint query_row = fused_row / QueryHeadsPerKVHead;
    const uint causal_end =
        committed_tokens + min(query_row, active_rows - 1) + 1;
    // The row sees the tokens of [start, its causal end): its window's, or
    // with no window its whole history's. Tokens and limit count from start,
    // so one unsigned comparison tests both ends: a token before start wraps
    // past every limit.
    const uint start = splash_attention_window_start<Window>(tree ? anchor + depth : causal_end - 1);
    const uint limit = min(visible_tokens, causal_end) - start;
    const uint token = token_start + column - start;
    // Bit j: the lane's token j is a row of the tree's block off the row's
    // path, which it does not see.
    uint off_path = 0;
    if (tree && token_start + N > anchor) {
#pragma unroll
      for (uint j = 0; j < TokensPerLane; ++j) {
        const uint slot = token_start + column + j;
        off_path |= uint(slot >= anchor && !((ancestors >> min(slot - anchor, 31u)) & 1u)) << j;
      }
    }
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j)
      seen[j] = token + j < limit && !((off_path >> j) & 1u);
  } else {
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j)
      seen[j] = true;
  }
  threadgroup const vec<Score, 4> *scores4 =
      reinterpret_cast<threadgroup const vec<Score, 4> *>(scores + fused_row * N + column);
  const uint vector = column / 4;
  float score[TokensPerLane];
  {
    float4 low = float4(scores4[0]), high = float4(scores4[1]);
    if constexpr (Quantized) {
      low *= key_scales[vector];
      high *= key_scales[vector + 1];
    }
    low *= score_scale;
    high *= score_scale;
    score[0] = low.x, score[1] = low.y, score[2] = low.z, score[3] = low.w;
    score[4] = high.x, score[5] = high.y, score[6] = high.z, score[7] = high.w;
  }
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    score[j] = seen[j] ? score[j] : -INFINITY;
    local_max = max(local_max, score[j]);
  }
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    probability[j] = seen[j] ? fast::exp(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  local_sum += simd_shuffle_xor(local_sum, 2);
  if (column == 0) {
    const float scale = next_max == -INFINITY || next_max == previous_max
                            ? 1.0f
                            : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
  // Masked tokens stay exactly zero whatever their stored value scale holds.
  float4 low_scales(1.0f), high_scales(1.0f);
  if constexpr (Quantized) {
    low_scales = value_scales[vector];
    high_scales = value_scales[vector + 1];
  }
  const float4 low(seen[0] ? probability[0] * low_scales.x : 0.0f,
                   seen[1] ? probability[1] * low_scales.y : 0.0f,
                   seen[2] ? probability[2] * low_scales.z : 0.0f,
                   seen[3] ? probability[3] * low_scales.w : 0.0f);
  const float4 high(seen[4] ? probability[4] * high_scales.x : 0.0f,
                    seen[5] ? probability[5] * high_scales.y : 0.0f,
                    seen[6] ? probability[6] * high_scales.z : 0.0f,
                    seen[7] ? probability[7] * high_scales.w : 0.0f);
  threadgroup bfloat4 *probabilities4 = reinterpret_cast<threadgroup bfloat4 *>(
      probabilities + fused_row * N + column);
  probabilities4[0] = bfloat4(low);
  probabilities4[1] = bfloat4(high);
}

// The tile's queries as INT8 codes with one scale per fused row, by the
// int8-activation rule (kernels/common/int8_activations.h), for the INT8 x
// INT8 score product. A row's softmax lanes quantize it, a quarter of its
// dimensions each, so each returns its own row's scale: NaN for a row holding
// an infinity or a NaN, whose scores are then NaN, as with bf16 queries.
// Lanes past those of M rows return 0.
template <uint M, uint HeadDim>
inline float splash_attention_query_codes(device const bfloat *queries, device int8_t *codes,
                                          uint thread_index) {
  constexpr uint LanesPerRow = SplashAttentionLanesPerRow;
  static_assert(LanesPerRow == 4, "two xor shuffles reduce a row's four lanes");
  constexpr uint Quarter = HeadDim / LanesPerRow;
  if (thread_index >= LanesPerRow * M)
    return 0.0f;
  const uint first = thread_index / LanesPerRow * HeadDim + thread_index % LanesPerRow * Quarter;
  device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(queries + first);
  float maximum = 0.0f;
  uint finite = 1;
#pragma unroll
  for (uint i = 0; i < Quarter / 4; ++i) {
    const bfloat4 query = source[i];
    finite &= !int8_activation_not_finite(query);
    const float4 value = abs(float4(query));
    maximum = max(maximum, max(max(value.x, value.y), max(value.z, value.w)));
  }
  maximum = max(maximum, simd_shuffle_xor(maximum, 1));
  maximum = max(maximum, simd_shuffle_xor(maximum, 2));
  finite &= simd_shuffle_xor(finite, 1);
  finite &= simd_shuffle_xor(finite, 2);
  const Int8Block block = int8_activation_block(maximum);
  device char4 *target = reinterpret_cast<device char4 *>(codes + first);
#pragma unroll
  for (uint i = 0; i < Quarter / 4; ++i)
    target[i] = char4(int8_activation_code(float4(source[i]), block.inverse));
  return as_type<float>(int8_activation_bits(block.scale, finite != 0));
}

// The 256 threads expand a packed page into a BF16 stage, used first
// for K and then, after the QK barrier, for V. Each thread takes half a
// group (16 consecutive dimensions) of one token's keys.
template <uint D>
inline void splash_q4_stage_keys(SplashKvPageTensors<SplashKvQ4> page, threadgroup bfloat *stage, uint thread_index) {
  constexpr ushort Block = SplashKvFormat<SplashKvQ4>::ScaleBlock;
  static_assert(D == 128 && SplashKvPageTokens == 32 && Block == 32);
  const uint key = thread_index * 16;
  const ushort4 codes = *reinterpret_cast<device const ushort4 *>(page.keys + key / 2);
  const half2 scale = page.key_scales[key / Block];
#pragma unroll
  for (ushort i = 0; i < 4; ++i)
    *reinterpret_cast<threadgroup bfloat4 *>(stage + key + i * 4) = splash_q4_expand4(codes[i], scale);
}

// A thread reads eight dimensions of V for two tokens. Fetch the codes
// and scales before the QK barrier and expand them after the softmax.
// A stale, non-finite scale beyond the last visible token must never
// reach PV, even at zero weight.
template <uint D> struct SplashQ4PageValues {
  static constexpr constant ushort N = SplashKvPageTokens, Block = SplashKvFormat<SplashKvQ4>::ScaleBlock;
  ushort token, dimension;
  half2 first, second;
  uchar2 codes[4];

  void load(SplashKvPageTensors<SplashKvQ4> page, uint live, uint thread_index) {
    token = (thread_index % 16) * 2;
    dimension = thread_index / 16 * 8;
    const auto scale = [&](ushort t) {
      return t < live ? page.value_scales[t * (D / Block) + dimension / Block] : half2(0);
    };
    first = scale(token);
    second = scale(token + 1);
#pragma unroll
    for (ushort i = 0; i < 4; ++i)
      codes[i] = *reinterpret_cast<device const uchar2 *>(page.values + (dimension / 2 + i) * N + token);
  }

  void store(threadgroup bfloat *stage) const {
#pragma unroll
    for (ushort i = 0; i < 4; ++i) {
      const ushort d = dimension + i * 2;
      const bfloat2 a = splash_q4_expand(codes[i].x, first), b = splash_q4_expand(codes[i].y, second);
      *reinterpret_cast<threadgroup bfloat2 *>(stage + d * N + token) = bfloat2(a.x, b.x);
      *reinterpret_cast<threadgroup bfloat2 *>(stage + (d + 1) * N + token) = bfloat2(a.y, b.y);
    }
  }
};

// One tile over its split's pages, whose K/V it reads in place or, for
// packed Q4, through a BF16 stage: a tile (or a part of one) of
// RowsPerTile rows. Queries are KV-head-major
// [kv head][row][query head in group][dimension], so the tile's fused rows
// form one contiguous M x D tensor. Each page is reached through its table
// entry (kv_extent.h).
// Three barriers per page order the score store, the softmax and the
// probability reads of PV. Packed pages use the same three barriers.
// Int8Queries (INT8 K/V only) scores the tile's queries as INT8 codes
// against the INT8 keys, exact in int32 (|sum| < 2^22 at 256 dimensions);
// the codes live in the threadgroup's own partials slot, which it writes
// only after its last page.
// A tree's tile (SplashAttentionTree) masks each row to its path's rows of
// the block; its K/V, the store's, sit at the slots of their rows before
// any tile runs, so a row of a later tile reads its ancestors' from them.
// A plane of 4-bit codes (kv_paging.h splash_kv_grouped) is
// read from `key_tile` or `value_tile` (N x HeadDim int8 each), expanded
// without a barrier of its own: the first page's keys before the loop, a
// page's values beside its softmax and the next page's keys beside its PV,
// each after the barrier that ends the last read of its tile. A tensor read
// in place takes none.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim,
          uint Window, typename CacheElement, bool Int8Queries, class... KvTiles>
inline void splash_paged_attention_tile(
    device bfloat *tile_queries, device const SplashKvPage *page_table,
    SplashKvLayer kv, uint kv_head, uint committed_tokens, uint active_rows, uint splits,
    uint split, device float *partials, device float *statistics, ulong slot,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    SplashAttentionTree tree, uint thread_index, threadgroup bfloat *stage, KvTiles... tiles) {
  constexpr ushort M = RowsPerTile * QueryHeadsPerKVHead;
  using Planes = SplashKvPlanes<CacheElement>;
  constexpr bool Packed = is_same<CacheElement, SplashKvQ4>::value;
  // A rotated format's 4-bit planes are expanded to int8 levels in
  // `key_tile` and `value_tile`; Q4's to BF16 in `stage`; every other plane
  // reads one element a dimension in place.
  static_assert(Packed || splash_kv_element_per_dimension<CacheElement>() || Planes::Rotated,
                "the page loop reads one element a dimension");
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  constexpr bool PackedKeys = splash_kv_grouped<CacheElement, false>();
  constexpr bool PackedValues = splash_kv_grouped<CacheElement, true>();
  // The pointers a page's keys and values reach the matmuls through.
  using KeyPointer = conditional_t<Packed, threadgroup bfloat *,
                                   conditional_t<PackedKeys, threadgroup int8_t *, device typename Planes::Key *>>;
  using ValuePointer = conditional_t<Packed, threadgroup bfloat *,
                                     conditional_t<PackedValues, threadgroup int8_t *, device typename Planes::Value *>>;
  constexpr ushort N = SplashKvPageTokens;
  constexpr ushort D = HeadDim;
  const bool in_tree = tree.rows != nullptr;
  uint visible_tokens = committed_tokens + active_rows;
  uint pages = splash_attention_pages(visible_tokens);
  uint first_page = 0;
  if constexpr (Window != 0)
    first_page = splash_attention_first_page<Window>(
        splash_attention_window_position(in_tree, tree.anchor, committed_tokens));
  uint per_split = splash_attention_pages_per_split(pages - first_page, splits);
  uint page_begin = first_page + split * per_split;
  if (page_begin >= pages)
    return;
  uint page_end = min(pages, page_begin + per_split);
  static_assert(Quantized || !Int8Queries, "INT8 queries take INT8 keys");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  device QueryElement *queries;
  float score_scale = splash_attention_scale<HeadDim>();
  if constexpr (Int8Queries) {
    queries = reinterpret_cast<device int8_t *>(partials + slot * M * D);
    score_scale *= splash_attention_query_codes<M, HeadDim>(tile_queries, queries, thread_index);
  } else {
    queries = tile_queries;
  }
  if (thread_index < M) {
    row_max[thread_index] = -INFINITY;
    row_sum[thread_index] = 0.0f;
  }
  // A tree row's ancestors and depth, for its softmax lanes.
  uint ancestors = 0, depth = 0;
  if (in_tree && thread_index < SplashAttentionLanesPerRow * M) {
    const SplashTreeRow place =
        tree.rows[min(thread_index / SplashAttentionLanesPerRow / QueryHeadsPerKVHead, active_rows - 1)];
    ancestors = place.ancestors;
    depth = place.depth;
  }
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, kv_head);
  // The split reserves 64 rows of scores even for a partial tile.
  // At D = 128 that is the size of one expanded plane (8 KiB).
  // Stage the first K now; subsequent pages use the previous scores.
  SplashKvPageTensors<CacheElement> tensors{};
  if constexpr (Packed) {
    constexpr uint Capacity = SPLASH_ATTENTION_TILE_ROWS * QueryHeadsPerKVHead /
                              SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead);
    static_assert(Capacity * sizeof(Score) == D * sizeof(bfloat));
    tensors = addressing.page(page_table[page_begin]);
    splash_q4_stage_keys<D>(tensors, stage, thread_index);
  }
  if constexpr (PackedKeys)
    splash_kv_packed_expand_keys<HeadDim, Planes::KeyBits>(addressing.page(page_table[page_begin]).keys,
                                                           splash_kv_tile<0>(tiles...), thread_index);
  // Share staged keys and, for INT8 queries, the codes written to device memory.
  threadgroup_barrier(Int8Queries ? mem_flags::mem_threadgroup | mem_flags::mem_device
                                  : mem_flags::mem_threadgroup);

  threadgroup Score *page_score_tile = reinterpret_cast<threadgroup Score *>(scores);
  auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto pt = tensor(probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto p0 = pt.slice<N, M>(0, 0);
  auto key_type = tensor(static_cast<KeyPointer>(nullptr), dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto value_type = tensor(static_cast<ValuePointer>(nullptr), dextents<int, 2>{N, D}, array<int, 2>{1, N});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = key_type.template slice<D, N>(0, 0);
  auto v0 = value_type.template slice<N, D>(0, 0);
  // QK writes a complete page score tile, the softmax applies an INT8 page's
  // key scales and PV accumulates the running output.
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, N, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(v0), float>();
  // Uniform capacity partitions the logical tile across eight 32-lane groups.
  // Equality proves no padding; otherwise only valid entries may be accessed.
  const bool running_full =
      uint(running.get_capacity()) * (8u * 32u) == uint(M) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  const SplashAttentionWholePages whole =
      splash_attention_whole_pages<Window>(committed_tokens, active_rows, in_tree, tree.anchor);
  for (uint page = page_begin; page < page_end; ++page) {
    uint token_start = page * N;
    KeyPointer keys;
    ValuePointer values;
    device const float *key_scales = nullptr, *value_scales = nullptr;
    if constexpr (Packed) {
      keys = stage;
      values = stage;
    } else {
      tensors = addressing.page(page_table[page]);
      keys = splash_kv_read_plane<PackedKeys, 0>(tensors.keys, tiles...);
      values = splash_kv_read_plane<PackedValues, 1>(tensors.values, tiles...);
      key_scales = tensors.key_scales;
      value_scales = tensors.value_scales;
    }
    auto kt = tensor(keys, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto vt = tensor(values, dextents<int, 2>{N, D}, array<int, 2>{1, N});

    auto page_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(k0), Score>();
    // One full-dimension product initializes the score CT through MPP.
    auto ks = kt.template slice<D, N>(0, 0);
    qk.run(q0, ks, page_scores);
    auto st = tensor(page_score_tile, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    page_scores.store(st.template slice<N, M>(0, 0));
    SplashQ4PageValues<D> pending;
    if constexpr (Packed)
      pending.load(tensors, visible_tokens - token_start, thread_index);
    if (thread_index == 0)
      atomic_store_explicit(rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (page >= whole.begin && page < whole.end)
      splash_attention_page_softmax<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, false>(
          page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale, rescale,
          reinterpret_cast<device const float4 *>(key_scales),
          reinterpret_cast<device const float4 *>(value_scales), token_start,
          visible_tokens, committed_tokens, active_rows, in_tree, tree.anchor, ancestors, depth, thread_index);
    else
      splash_attention_page_softmax<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, true>(
          page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale, rescale,
          reinterpret_cast<device const float4 *>(key_scales),
          reinterpret_cast<device const float4 *>(value_scales), token_start,
          visible_tokens, committed_tokens, active_rows, in_tree, tree.anchor, ancestors, depth, thread_index);
    if constexpr (PackedValues)
      splash_kv_packed_expand_values<HeadDim>(tensors.values, splash_kv_tile<1>(tiles...), thread_index);
    if constexpr (Packed)
      pending.store(stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (Packed) {
      // The softmax no longer needs the scores. Reuse their space for
      // the next K. The current V stays in vt until the PV barrier.
      if (page + 1 < page_end) {
        tensors = addressing.page(page_table[page + 1]);
        auto next = reinterpret_cast<threadgroup bfloat *>(page_score_tile);
        splash_q4_stage_keys<D>(tensors, next, thread_index);
        page_score_tile = reinterpret_cast<threadgroup Score *>(stage);
        stage = next;
      }
    }
    if (atomic_load_explicit(rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index))
          continue;
        auto coordinates = running.get_multidimensional_index(index);
        running[index] *= previous_scale[coordinates[1]];
      }
    }
    auto vs = vt.template slice<N, D>(0, 0);
    pv.run(p0, vs, running);
    if constexpr (PackedKeys) {
      if (page + 1 < page_end)
        splash_kv_packed_expand_keys<HeadDim, Planes::KeyBits>(addressing.page(page_table[page + 1]).keys, splash_kv_tile<0>(tiles...),
                                                               thread_index);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto target = tensor(partials + slot * M * D, dextents<int, 2>{D, M},
                       array<int, 2>{1, D});
  running.store(target.slice<D, M>(0, 0));
  if (thread_index < M) {
    statistics[(slot * M + thread_index) * 2] = row_max[thread_index];
    statistics[(slot * M + thread_index) * 2 + 1] = row_sum[thread_index];
  }
}

// The sink of a fused row's query head among its group's, or with none a
// logit below every score.
template <uint QueryHeadsPerKVHead> inline float splash_row_sink(uint) { return -INFINITY; }

template <uint QueryHeadsPerKVHead>
inline float splash_row_sink(uint fused_row, device const float *group_sinks) {
  return group_sinks[fused_row % QueryHeadsPerKVHead];
}

// Partials are [slot][fused row][dimension]; statistics are
// [slot][fused row]{max, sum}. The callers lay a sequence's slots out from its
// first_slot as [tile][KV head][part][split], a sparse tile being one part.
// Combines the first `written` splits of one fused row in split order, a
// threadgroup of HeadDim threads, one per output dimension. The statistics
// are shared by all output dimensions: each split's {weight, sum} is staged
// once per row in `weights` by the thread at its split's index (written never
// exceeds HeadDim), so the loop over splits reads no statistics from device
// memory while each lane streams one dimension of the partials; the row's
// value comes back to each thread, its dimension's, and a row past the tile's
// active rows is zero, rounded to Out (bf16; a rotated format's reduce takes
// fp32, which it rounds once it has turned it back). A threadgroup owns one
// fused row, so it returns uniformly.
// A row of one split without sinks is that split's partial over its sum, as
// the general path computes it: the split's weight, exp(0), is exactly one.
// Such a row skips the reduction of the maxima and both barriers. With a sink
// a lone split's weight is exp(maximum - max(maximum, sink)), so a row with
// sinks takes the general path.
// A layer's learned sinks come as group_sinks, a logit per query head of the
// tile's KV head (its GQA group), and none without: the row's query head's
// sink is one more key, with no value, of the softmax (the scores' scale
// already applied), so it enters the maximum and, after the splits in their
// order, the denominator.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim, typename Out = bfloat, class... GroupSinks>
inline Out splash_attention_combine_splits(
    device const float *partials, device const float *statistics, uint active_rows, uint written,
    ulong head_slot, uint fused_row, uint thread_index,
    threadgroup float2 *weights, threadgroup float *group_values,
    GroupSinks... group_sinks) {
  constexpr bool Sinks = sizeof...(GroupSinks) != 0;
  constexpr uint M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint D = HeadDim;
  static_assert(D >= SPLASH_ATTENTION_MAXIMUM_SPLITS, "a thread per split");
  if (fused_row / QueryHeadsPerKVHead >= active_rows)
    return Out(0.0f);
  device const float2 *split_statistics = reinterpret_cast<device const float2 *>(statistics);
  if (written == 1 && !Sinks) {
    const ulong row = head_slot * M + fused_row;
    const float denominator = split_statistics[row].y;
    return Out(denominator > 0.0f ? partials[row * D + thread_index] / denominator : 0.0f);
  }
  const uint lane = thread_index % 32, sg = thread_index / 32;
  const float2 statistic =
      thread_index < written ? split_statistics[(head_slot + thread_index) * M + fused_row] : float2(-INFINITY, 0.0f);
  const float group_maximum = simd_max(statistic.x);
  if (lane == 0) group_values[sg] = group_maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float split_maximum = simd_max(lane < D / 32 ? group_values[lane] : -INFINITY);
  const float sink = splash_row_sink<QueryHeadsPerKVHead>(fused_row, group_sinks...);
  const float row_maximum = Sinks ? max(split_maximum, sink) : split_maximum;
  if (thread_index < written)
    weights[thread_index] = float2(fast::exp(statistic.x - row_maximum), statistic.y);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float numerator = 0.0f, denominator = 0.0f;
  // Keep both accumulations in the original split order. A parallel sum of
  // the denominator changes speculative acceptance on real model prompts.
  for (uint split = 0; split < written; ++split) {
    const float2 staged = weights[split];
    numerator += staged.x *
        partials[((head_slot + split) * M + fused_row) * D + thread_index];
    denominator += staged.x * staged.y;
  }
  if constexpr (Sinks)
    denominator += fast::exp(sink - row_maximum);
  return Out(denominator > 0.0f ? numerator / denominator : 0.0f);
}

// The sinks of KV head kv_head's query heads (its GQA group) among a
// layer's, one per query head.
template <uint QueryHeadsPerKVHead>
inline device const float *splash_group_sinks(uint kv_head, device const float *sinks) {
  return sinks + kv_head * QueryHeadsPerKVHead;
}

// Fused row `fused_row` of a tile run as Parts parts
// (splash_attention_tile_part) combines the splits of its part's page loop:
// those that own at least one page wrote their partials, and the partition
// is recomputed here, of the same Window and, for a tree's tile, from the
// same anchor. A part past the tile's active rows ran no split; its rows are
// zero.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint Parts, uint HeadDim,
          uint Window, typename Out = bfloat, class... GroupSinks>
inline Out splash_attention_reduce_row(
    device const float *partials, device const float *statistics, SplashAttentionTile whole, uint slot_stride,
    bool tree, uint anchor, uint fused_row, uint thread_index, threadgroup float2 *weights,
    threadgroup float *group_values, GroupSinks... group_sinks) {
  constexpr uint PartRows = RowsPerTile / Parts;
  constexpr uint PartM = PartRows * QueryHeadsPerKVHead;
  const SplashAttentionTile tile =
      splash_attention_tile_part<QueryHeadsPerKVHead, RowsPerTile, Parts, HeadDim>(
          whole, fused_row / PartM, slot_stride);
  if (!tile.active)
    return Out(0.0f);
  uint pages = splash_attention_pages(tile.first_position + tile.active_rows);
  if constexpr (Window != 0)
    pages -= splash_attention_first_page<Window>(splash_attention_window_position(tree, anchor, tile.first_position));
  const uint per_split = splash_attention_pages_per_split(pages, tile.splits);
  const uint written = (pages + per_split - 1) / per_split;
  return splash_attention_combine_splits<QueryHeadsPerKVHead, PartRows, HeadDim, Out>(
      partials, statistics, tile.active_rows, written, tile.first_slot, fused_row % PartM, thread_index, weights,
      group_values, group_sinks...);
}
