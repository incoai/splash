#pragma once

#include "metal/kernels/common/kv_nvfp4.h"
#include "metal/kernels/common/kv_packed.h"
#include "metal/kernels/common/paged_attention_tile.h"

// Sparse paged attention: a tile of RowsPerTile query rows of one KV head
// attends only to the blocks of SPLASH_ATTENTION_BLOCK_TOKENS tokens its block
// list names, each entry a block and the tile's rows that attend it
// (metal/abi/PagedAttention.h), or, without a list, to every block of its
// history. Its KV layout keeps values token-major like keys
// (kv::Layout::valuesTokenMajor), so each block's keys and values are a
// contiguous run of its page. A step gathers SplashSparseStep::Blocks blocks'
// keys into threadgroup memory, a tile of Tokens tokens, and runs the same
// MPP QK as the page loop on it; the softmax masks each row's tokens in
// blocks it does not attend and past its causal end; the step's values then
// take the keys' place for PV. A format whose stage is not its pages'
// element (NVFP4's, staged BF16) expands each block of a token's values into
// the stage as it gathers it, and the tile is then its staged format's; a
// rotated format stages INT8's codes as they are and its 4-bit codes
// expanded to their int8 levels (kv_packed.h), and runs INT8's arithmetic.
// Splits share the list out in equal runs of whole partition units.

// The list entry of a step's slot past the list's end.
constant uint SplashSparseNoEntry = 0xffffffffu;
// Splits take runs of whole units of this many blocks, a multiple of every
// format's step, so that the split and reduce kernels of either format share
// one partition.
constant uint SplashSparsePartitionBlocks = SPLASH_SPARSE_PARTITION_BLOCKS;
// A split takes at least this many entries of a long list: it writes
// partials of every row of its part, which the reduce reads back, and
// fewer blocks per split would move more partials than KV. A short list
// (one below the QSA budget, or a lane's without one) spreads over at least
// SplashSparseMinimumSplits splits of a partition unit each instead, as the
// page loop's history does, so that a single lane's few threadgroups do not
// leave the GPU idle.
constant uint SplashSparseSplitBlocks = SPLASH_SPARSE_SPLIT_BLOCKS;
constant uint SplashSparseMinimumSplits = SPLASH_SPARSE_MINIMUM_SPLITS;
constant uint SplashSparseBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;

template <typename CacheElement, uint QueryHeadsPerKVHead> struct SplashSparseStep {
  // 32 tokens, or 16 of a group of twelve staged BF16: there 32 took a 12-core
  // M6 14-20% more a verify layer at four lanes of 8 rows, if 11-15% less at
  // four of 16 and at eight, and a 16-core M5 Pro from 5% less to 2% more.
  static constexpr constant uint Blocks =
      sizeof(typename SplashKvFormat<CacheElement>::Staged) == 1 || QueryHeadsPerKVHead <= 8 ? 8 : 4;
  static constexpr constant uint Tokens = Blocks * SplashSparseBlockTokens;
};

static_assert(SplashSparsePartitionBlocks % SplashSparseStep<int8_t, 12>::Blocks == 0 &&
                  SplashSparsePartitionBlocks % SplashSparseStep<bfloat, 8>::Blocks == 0 &&
                  SplashSparsePartitionBlocks % SplashSparseStep<bfloat, 12>::Blocks == 0 &&
                  SplashSparsePartitionBlocks % SplashSparseStep<SplashKvNvfp4, 8>::Blocks == 0,
              "a partition unit is whole steps of every format");
static_assert(SplashKvPageTokens % SplashSparseBlockTokens == 0,
              "a page holds whole blocks");

// The entries one split takes of a list of `count`, of at most `splits`
// splits: an equal share in whole partition units, of at least
// SplashSparseSplitBlocks entries, over at least SplashSparseMinimumSplits
// splits where the list has as many units. It depends on the list and the
// splits the step's tiles share (ops::PagedAttention::plan). Every split past
// the written ones takes none.
inline uint splash_sparse_split_entries(uint count, uint splits) {
  const uint units = (count + SplashSparsePartitionBlocks - 1) / SplashSparsePartitionBlocks;
  const uint used = clamp(max((count + SplashSparseSplitBlocks - 1) / SplashSparseSplitBlocks,
                              min(SplashSparseMinimumSplits, units)),
                          1u, splits);
  const uint share = (count + used - 1) / used;
  return (share + SplashSparsePartitionBlocks - 1) / SplashSparsePartitionBlocks *
         SplashSparsePartitionBlocks;
}

inline uint splash_sparse_written_splits(uint count, uint splits) {
  const uint per_split = splash_sparse_split_entries(count, splits);
  return per_split ? (count + per_split - 1) / per_split : 0;
}

// The blocks a tile's rows see without a list: every block up to the last
// row's token.
inline uint splash_sparse_history_blocks(uint first_position, uint active_rows) {
  return (first_position + active_rows + SplashSparseBlockTokens - 1) /
         SplashSparseBlockTokens;
}

// The entries of list `index` of the bound lists, at most its stride, or
// without a stride (no lists bound) the blocks of the part's history.
inline uint splash_sparse_list_count(device const uint *counts, uint stride, uint index,
                                     uint first_position, uint active_rows) {
  return stride ? min(counts[index], stride) : splash_sparse_history_blocks(first_position, active_rows);
}

// The scratch of a sparse tile: the step's list entries and precomputed block
// base pointers (key rows and, for scaled formats, key scales), its staged
// keys or values [token][dimension] and, for INT8, per-token scales, and the
// page loop's scores, probabilities and row statistics. Each format's holds
// only what it reads: with INT8's scales in it too, a verify layer of a
// 16-core M5 Pro took up to 4% longer over NVFP4 and BF16 pages.
template <typename CacheElement, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim>
struct SplashSparseScratch {
  static constexpr constant uint M = RowsPerTile * QueryHeadsPerKVHead;
  static constexpr constant uint Blocks = SplashSparseStep<CacheElement, QueryHeadsPerKVHead>::Blocks;
  static constexpr constant uint Tokens = SplashSparseStep<CacheElement, QueryHeadsPerKVHead>::Tokens;
  using Stored = typename SplashKvFormat<CacheElement>::Stored;
  using Scale = typename SplashKvFormat<CacheElement>::Scale;
  uint entries[Blocks];
  device const Stored *key_rows[Blocks];
  device const Scale *key_scale_rows[Blocks];
  alignas(16) typename SplashKvFormat<CacheElement>::Staged stage[Tokens * HeadDim];
  alignas(16) float key_scales[Tokens];
  alignas(16) float value_scales[Tokens];
  alignas(16) float scores[M * Tokens];
  alignas(16) bfloat probabilities[M * Tokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  atomic_uint rescale;
};

template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim>
struct SplashSparseScratch<bfloat, QueryHeadsPerKVHead, RowsPerTile, HeadDim> {
  static constexpr constant uint M = RowsPerTile * QueryHeadsPerKVHead;
  static constexpr constant uint Blocks = SplashSparseStep<bfloat, QueryHeadsPerKVHead>::Blocks;
  static constexpr constant uint Tokens = SplashSparseStep<bfloat, QueryHeadsPerKVHead>::Tokens;
  uint entries[Blocks];
  device const bfloat *key_rows[Blocks];
  alignas(16) bfloat stage[Tokens * HeadDim];
  alignas(16) float scores[M * Tokens];
  alignas(16) bfloat probabilities[M * Tokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  atomic_uint rescale;
};

template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim>
struct SplashSparseScratch<SplashKvNvfp4, QueryHeadsPerKVHead, RowsPerTile, HeadDim> {
  static constexpr constant uint M = RowsPerTile * QueryHeadsPerKVHead;
  static constexpr constant uint Blocks = SplashSparseStep<SplashKvNvfp4, QueryHeadsPerKVHead>::Blocks;
  static constexpr constant uint Tokens = SplashSparseStep<SplashKvNvfp4, QueryHeadsPerKVHead>::Tokens;
  uint entries[Blocks];
  device const uchar *key_rows[Blocks];
  device const uchar *key_scale_rows[Blocks];
  alignas(16) bfloat stage[Tokens * HeadDim];
  alignas(16) float scores[M * Tokens];
  alignas(16) bfloat probabilities[M * Tokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  atomic_uint rescale;
};

// A rotated format's (kv_paging.h SplashKvRotated): INT8's, with each slot's
// page and its block's place in it in place of a row pointer, since its key
// and value planes differ in width (splash_sparse_gather_rotated).
template <uint KeyBits, uint ValueBits, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim>
struct SplashSparseScratch<SplashKvRotated<KeyBits, ValueBits>, QueryHeadsPerKVHead, RowsPerTile, HeadDim> {
  using CacheElement = SplashKvRotated<KeyBits, ValueBits>;
  static constexpr constant uint M = RowsPerTile * QueryHeadsPerKVHead;
  static constexpr constant uint Blocks = SplashSparseStep<CacheElement, QueryHeadsPerKVHead>::Blocks;
  static constexpr constant uint Tokens = SplashSparseStep<CacheElement, QueryHeadsPerKVHead>::Tokens;
  uint entries[Blocks];
  SplashKvPage pages[Blocks];
  uint places[Blocks];
  device const float *key_scale_rows[Blocks];
  alignas(16) int8_t stage[Tokens * HeadDim];
  alignas(16) float key_scales[Tokens];
  alignas(16) float value_scales[Tokens];
  alignas(16) float scores[M * Tokens];
  alignas(16) bfloat probabilities[M * Tokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  atomic_uint rescale;
};

// Expands `Tokens` tokens of NVFP4 keys or values from precomputed block base
// pointers into the BF16 stage, a 16-byte code pair (32 dimensions) a thread.
template <uint KVHeads, uint HeadDim, uint Tokens>
inline void splash_sparse_gather_nvfp4(
    threadgroup bfloat *stage, device const uchar *const threadgroup *key_rows,
    device const uchar *const threadgroup *key_scale_rows,
    ulong data_delta, ulong scale_delta, uint thread_index) {
  constexpr uint D = HeadDim;
  using Format = SplashKvFormat<SplashKvNvfp4>;
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, SplashKvNvfp4>;
  static_assert(D % (2 * Format::ScaleBlock) == 0, "head dimension is whole NVFP4 scale-block pairs");
  constexpr uint RowPairs = D / (2 * Format::ScaleBlock);
  static_assert(Tokens * RowPairs == 256, "every thread takes a code pair");
  for (uint p = thread_index; p < Tokens * RowPairs; p += 256) {
    const uint token = p / RowPairs;
    const uint slot = token / SplashSparseBlockTokens;
    const uint pair_in_row = p % RowPairs;
    uint4 low0 = 0, high0 = 0, low1 = 0, high1 = 0;
    device const uchar *base_codes = key_rows[slot];
    if (base_codes) {
      const uint in_block = token % SplashSparseBlockTokens;
      device const uchar *row = base_codes + data_delta + ulong(in_block) * Bytes::TokenData;
      device const uchar *scales = key_scale_rows[slot] + scale_delta + ulong(in_block) * Bytes::TokenScale;
      const uint4 codes = reinterpret_cast<device const uint4 *>(row)[pair_in_row];
      const ushort scale_pair = reinterpret_cast<device const ushort *>(scales)[pair_in_row];
      splash_nvfp4_expand(codes.xy, scale_pair & 0xFFu, low0, high0);
      splash_nvfp4_expand(codes.zw, scale_pair >> 8, low1, high1);
    }
    threadgroup uint4 *target = reinterpret_cast<threadgroup uint4 *>(stage + token * D) + 4 * pair_in_row;
    target[0] = low0;
    target[1] = high0;
    target[2] = low1;
    target[3] = high1;
  }
}

// A rotated format's gather of one plane (keys or, Values, values, both
// token-major) into its INT8 stage, 16 bytes of a page a thread at a time,
// from each slot's page and its block's place in it (SplashSparseScratch's
// rotated form: its planes differ in width, so no one pointer and offset
// reaches both): a row of 4-bit codes (two a byte) becomes 32 int8 levels
// for each 16 bytes, one group of the row (kv_packed.h). Tokens of a slot
// past the list's end are zero, so that their products are too.
template <uint KVHeads, uint HeadDim, typename CacheElement, uint Tokens, bool Values>
inline void splash_sparse_gather_rotated(threadgroup int8_t *stage, threadgroup const uint *entries,
                                         threadgroup const SplashKvPage *pages, threadgroup const uint *places,
                                         const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing,
                                         uint thread_index) {
  using Planes = SplashKvPlanes<CacheElement>;
  constexpr uint D = HeadDim;
  constexpr uint Bits = Values ? Planes::ValueBits : Planes::KeyBits;
  constexpr uint Packing = Bits < 8 ? 2 : 1;
  constexpr uint RowChunks = D / Packing / 16;
  for (uint chunk = thread_index; chunk < Tokens * RowChunks; chunk += 256) {
    const uint token = chunk / RowChunks;
    const uint slot = token / SplashSparseBlockTokens;
    const bool listed = entries[slot] != SplashSparseNoEntry;
    uint4 data = 0;
    device const uchar *slab = nullptr;
    uint row_chunk = 0;
    if (listed) {
      const uint page_token = places[slot] * SplashSparseBlockTokens + token % SplashSparseBlockTokens;
      const SplashKvPageTensors<CacheElement> tensors = addressing.page(pages[slot]);
      slab = Values ? reinterpret_cast<device const uchar *>(tensors.values)
                    : reinterpret_cast<device const uchar *>(tensors.keys);
      row_chunk = page_token * RowChunks + chunk % RowChunks;
      data = reinterpret_cast<device const uint4 *>(slab)[row_chunk];
    }
    threadgroup uint4 *target = reinterpret_cast<threadgroup uint4 *>(stage + token * D) + chunk % RowChunks * Packing;
    if constexpr (Packing == 1)
      target[0] = data;
    else if (listed)
      splash_kv_expand_token_chunk<HeadDim, Bits>(slab, row_chunk, data, reinterpret_cast<threadgroup char4 *>(target));
    else
      for (uint i = 0; i < 8; ++i)
        reinterpret_cast<threadgroup char4 *>(target)[i] = char4(0);
  }
}

// Copies one tensor's rows of the step's tokens (keys or values, both
// token-major) from precomputed block base pointers into the stage, 16 bytes a
// thread at a time; tokens of a slot past the list's end are zero, so that
// their products are too.
template <uint HeadDim, typename CacheElement, uint Tokens>
inline void splash_sparse_gather(
    threadgroup typename SplashKvFormat<CacheElement>::Staged *stage,
    device const CacheElement *const threadgroup *key_rows,
    ulong elem_delta, uint thread_index) {
  constexpr uint D = HeadDim;
  static_assert(splash_kv_element_per_dimension<CacheElement>(), "a format of one element a dimension");
  constexpr uint RowChunks = D * sizeof(CacheElement) / 16;
  for (uint chunk = thread_index; chunk < Tokens * RowChunks; chunk += 256) {
    const uint token = chunk / RowChunks;
    const uint slot = token / SplashSparseBlockTokens;
    uint4 data = 0;
    device const CacheElement *base = key_rows[slot];
    if (base) {
      const uint in_block = token % SplashSparseBlockTokens;
      device const CacheElement *row = base + elem_delta + ulong(in_block) * D;
      data = reinterpret_cast<device const uint4 *>(row)[chunk % RowChunks];
    }
    reinterpret_cast<threadgroup uint4 *>(stage + token * D)[chunk % RowChunks] = data;
  }
}

// One softmax lane of a step: eight consecutive tokens (two blocks) of one
// fused row, whose key-scaled scores become value-scaled bf16 probabilities
// as in splash_attention_page_softmax. A token counts when the row's bit of
// its block's entry (its row of the part) is set and it is not past the row's
// causal end, nor, for a tree's row (SplashAttentionTree), a row of its block
// off its path or, through a list, one its row mask (`attended`, the
// indexer's of the part's rows) leaves out; rows past the part's active ones
// mirror the last active row.
template <uint QueryHeadsPerKVHead, uint Tokens, uint HeadDim, bool Quantized>
inline void splash_sparse_softmax_lane(
    threadgroup const float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    threadgroup const float *key_scales, threadgroup const float *value_scales,
    threadgroup const uint *entries, uint first_position, uint active_rows,
    SplashAttentionTree tree, device const uint *attended, uint lane_index) {
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = Tokens / TokensPerLane;
  constexpr float Scale = splash_attention_scale<HeadDim>();
  static_assert(TokensPerLane == 2 * SplashSparseBlockTokens, "a lane's tokens are two blocks");
  static_assert(LanesPerRow == 2 || LanesPerRow == 4, "a row's lanes shuffle as a pair or a quad");
  const uint fused_row = lane_index / LanesPerRow;
  const uint column = lane_index % LanesPerRow * TokensPerLane;
  const uint row = min(fused_row / QueryHeadsPerKVHead, active_rows - 1);
  const uint causal_end = first_position + row + 1;
  // Of a tree's block, the row's path, through a list only its rows in
  // blocks the row attends: every other token sees all of it.
  const uint anchor = tree.rows ? tree.anchor : causal_end;
  const uint ancestors = tree.rows ? tree.rows[row].ancestors & (attended ? attended[row] : ~0u) : 0u;
  uint allowed = 0;
#pragma unroll
  for (uint slot = 0; slot < 2; ++slot) {
    const uint entry = entries[column / SplashSparseBlockTokens + slot];
    if (entry == SplashSparseNoEntry || !((entry >> row) & 1u))
      continue;
    const uint first = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * SplashSparseBlockTokens;
#pragma unroll
    for (uint t = 0; t < SplashSparseBlockTokens; ++t)
      if (first + t < causal_end &&
          (first + t < anchor || ((ancestors >> min(first + t - anchor, 31u)) & 1u)))
        allowed |= 1u << (slot * SplashSparseBlockTokens + t);
  }
  float score[TokensPerLane];
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    float value = scores[fused_row * Tokens + column + j];
    if constexpr (Quantized)
      value *= key_scales[column + j];
    score[j] = (allowed >> j) & 1u ? value * Scale : -INFINITY;
  }
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j)
    local_max = max(local_max, score[j]);
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  if (LanesPerRow == 4)
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    probability[j] = (allowed >> j) & 1u ? fast::exp(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  if (LanesPerRow == 4)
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
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    float weighted = probability[j];
    if constexpr (Quantized)
      weighted = (allowed >> j) & 1u ? weighted * value_scales[column + j] : 0.0f;
    probabilities[fused_row * Tokens + column + j] = bfloat(weighted);
  }
}

// One part of a tile over its split's run of the part's block list (`list`,
// `count` entries), or with a null list over its history's blocks, writing
// its rows of the split's partials and statistics as the page loop does: the
// part's RowsPerTile rows, first_row of the tile's SPLASH_ATTENTION_TILE_ROWS
// on, its list's rows, at first_position on, a tree's (`tree`) each masked to
// its path's rows of its block and, through a list, to those of them its row
// mask holds (`attended`, a word per row of the part, null without a list);
// queries are its fused rows [row][query head][dimension] of one KV head.
// A Located tile reads an entry's block where the list's `locations`
// (metal/abi/PagedAttention.h) name, a place in a page of location_pages,
// unless the location is SPLASH_ATTENTION_PAGED; another tile takes no
// locations. An entry past the tile's history counts as none, so no list makes
// the tile read past its page table.
// One initial barrier publishes the first step's metadata. Each step then
// publishes keys and scales before QK, scores before the values replace the
// keys, and values, probabilities and row statistics before PV. With another
// step to run, its metadata loads alongside PV, after the rescale of the
// running output: the tile's registers peak in the rescale, and loads issued
// before it held theirs through it, which made the tiles of 96 rows (before
// they ran in parts) spill more to the stack and run slower. A fourth barrier
// publishes that metadata and
// protects PV's stage until the next gather.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim,
          typename CacheElement, bool Located = false>
inline void splash_sparse_attention_tile(
    device bfloat *tile_queries, device const SplashKvPage *page_table,
    SplashKvLayer kv, uint kv_head, uint first_position, uint first_row, uint active_rows,
    device const uint *list, uint count, device const uint *locations,
    device const SplashKvPage *location_pages, uint splits,
    uint split, device float *partials, device float *statistics, ulong slot,
    threadgroup SplashSparseScratch<CacheElement, QueryHeadsPerKVHead, RowsPerTile, HeadDim> &scratch,
    SplashAttentionTree tree, device const uint *attended, uint thread_index) {
  constexpr ushort M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr ushort N = SplashSparseStep<CacheElement, QueryHeadsPerKVHead>::Tokens;
  constexpr uint Blocks = SplashSparseStep<CacheElement, QueryHeadsPerKVHead>::Blocks;
  constexpr ushort D = HeadDim;
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  constexpr bool Nvfp4 = is_same<CacheElement, SplashKvNvfp4>::value;
  constexpr bool Rotated = SplashKvPlanes<CacheElement>::Rotated;
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  // A slot holds the whole tile's fused rows, an entry a bit per row of the
  // part.
  constexpr uint SlotM = SPLASH_ATTENTION_TILE_ROWS * QueryHeadsPerKVHead;
  constexpr uint AllRows = (1u << RowsPerTile) - 1u;
  static_assert(RowsPerTile <= SPLASH_ATTENTION_BLOCK_ROW_BITS, "an entry has a bit per row");
  const uint per_split = splash_sparse_split_entries(count, splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);
  const uint history = splash_sparse_history_blocks(first_position, active_rows);
  if (thread_index < M) {
    scratch.row_max[thread_index] = -INFINITY;
    scratch.row_sum[thread_index] = 0.0f;
  }

  auto qt = tensor(tile_queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  // The stage holds the step's keys, then its values, both [token][dimension].
  tensor<threadgroup Staged, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto q0 = qt.slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, kv_head);
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, N, false, false, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(stage0), float>();
  const bool running_full =
      uint(running.get_capacity()) * (8u * 32u) == uint(M) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  auto load_step_meta = [&](uint step_base) {
    if (thread_index < Blocks) {
      constexpr uint PageBlocks = SplashKvPageTokens / SplashSparseBlockTokens;
      const uint index = step_base + thread_index;
      uint entry = SplashSparseNoEntry;
      if (index < end)
        entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | AllRows;
      if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history)
        entry = SplashSparseNoEntry;
      const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
      scratch.entries[thread_index] = entry;
      if (entry == SplashSparseNoEntry) {
        if constexpr (!Rotated)
          scratch.key_rows[thread_index] = nullptr;
        if constexpr (Quantized || Nvfp4)
          scratch.key_scale_rows[thread_index] = nullptr;
      } else {
        using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
        SplashKvPage page;
        uint place;
        if constexpr (Located) {
          const uint location = locations[index];
          const bool paged = location == SPLASH_ATTENTION_PAGED;
          page = paged ? page_table[block / PageBlocks]
                       : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
          place = (paged ? block : location) % PageBlocks;
        } else {
          page = page_table[block / PageBlocks];
          place = block % PageBlocks;
        }
        const SplashKvPageTensors<CacheElement> tensors = addressing.page(page);
        const uint block_token = place * SplashSparseBlockTokens;
        if constexpr (Rotated) {
          scratch.pages[thread_index] = page;
          scratch.places[thread_index] = place;
          scratch.key_scale_rows[thread_index] = tensors.key_scales + block_token;
        } else if constexpr (Nvfp4) {
          scratch.key_rows[thread_index] = tensors.keys + ulong(block_token) * Bytes::TokenData;
          scratch.key_scale_rows[thread_index] = tensors.key_scales + ulong(block_token) * Bytes::TokenScale;
        } else {
          scratch.key_rows[thread_index] = tensors.keys + ulong(block_token) * D;
          if constexpr (Quantized)
            scratch.key_scale_rows[thread_index] = tensors.key_scales + block_token;
        }
      }
    }
  };
  load_step_meta(begin);
  if (thread_index == 0)
    atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = begin; step < end; step += Blocks) {
    if constexpr (Rotated) {
      splash_sparse_gather_rotated<KVHeads, HeadDim, CacheElement, N, false>(
          scratch.stage, scratch.entries, scratch.pages, scratch.places, addressing, thread_index);
    } else if constexpr (Nvfp4) {
      splash_sparse_gather_nvfp4<KVHeads, HeadDim, N>(
          scratch.stage, scratch.key_rows, scratch.key_scale_rows, 0u, 0u, thread_index);
    } else {
      splash_sparse_gather<HeadDim, CacheElement, N>(scratch.stage, scratch.key_rows, 0u, thread_index);
    }
    if constexpr (Quantized) {
      if (thread_index < N) {
        const uint slot_index = thread_index / SplashSparseBlockTokens;
        float key_scale = 0.0f, value_scale = 0.0f;
        device const float *base_scales = scratch.key_scale_rows[slot_index];
        if (base_scales) {
          const uint in_block = thread_index % SplashSparseBlockTokens;
          const ulong scale_delta = (addressing.value_scales_offset - addressing.key_scales_offset) / sizeof(float);
          key_scale = base_scales[in_block];
          value_scale = base_scales[scale_delta + in_block];
        }
        scratch.key_scales[thread_index] = key_scale;
        scratch.value_scales[thread_index] = value_scale;
      }
    }
    if (thread_index == 0)
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto step_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(stage0), float>();
    qk.run(q0, stage0, step_scores);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The values replace the keys in the stage while the softmax reads only
    // the scores and scales.
    if constexpr (Rotated) {
      splash_sparse_gather_rotated<KVHeads, HeadDim, CacheElement, N, true>(
          scratch.stage, scratch.entries, scratch.pages, scratch.places, addressing, thread_index);
    } else if constexpr (Nvfp4) {
      splash_sparse_gather_nvfp4<KVHeads, HeadDim, N>(
          scratch.stage, scratch.key_rows, scratch.key_scale_rows, addressing.values_offset,
          addressing.value_scales_offset - addressing.key_scales_offset, thread_index);
    } else {
      splash_sparse_gather<HeadDim, CacheElement, N>(
          scratch.stage, scratch.key_rows, addressing.values_offset / sizeof(CacheElement), thread_index);
    }
    threadgroup const float *k_scales = nullptr;
    threadgroup const float *v_scales = nullptr;
    if constexpr (Quantized) {
      k_scales = scratch.key_scales;
      v_scales = scratch.value_scales;
    }
    for (uint lane = thread_index; lane < M * N / 8; lane += 256)
      splash_sparse_softmax_lane<QueryHeadsPerKVHead, N, HeadDim, Quantized>(
          scratch.scores, scratch.probabilities, scratch.row_max, scratch.row_sum,
          scratch.previous_scale, &scratch.rescale, k_scales, v_scales,
          scratch.entries, first_position, active_rows, tree, attended, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index))
          continue;
        auto coordinates = running.get_multidimensional_index(index);
        running[index] *= scratch.previous_scale[coordinates[1]];
      }
    }
    const bool has_next = step + Blocks < end;
    if (has_next)
      load_step_meta(step + Blocks);
    pv.run(p0, stage0, running);
    if (has_next)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const ulong part = slot * SlotM + first_row * QueryHeadsPerKVHead;
  auto target = tensor(partials + part * D, dextents<int, 2>{D, M},
                       array<int, 2>{1, D});
  running.store(target.slice<D, M>(0, 0));
  if (thread_index < M) {
    statistics[(part + thread_index) * 2] = scratch.row_max[thread_index];
    statistics[(part + thread_index) * 2 + 1] = scratch.row_sum[thread_index];
  }
}
