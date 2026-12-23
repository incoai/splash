#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_table.h"

// A decode step's q/k projection writes every row it holds into its page
// slot (splash_store_kv_slot, attention_qkv_prepare.h), a lane's at the
// slots of its rows of its block; its commit here moves the accepted path's
// rows to the slots of their depths, and the rows past them stay unreachable
// until the next command starting at the same logical position overwrites
// them.

// Moves a lane's accepted path's K/V of one KV head of one layer region
// (SplashKvPathCommitParams): its row at depth k from the slot of its row to
// that of its depth, a threadgroup of HeadDim threads per (region and KV
// head, lane): threads copy one stored element each (two dimensions per
// byte for 4-bit pages), and the first threads also copy a scale apiece.
// Rows move in order of depth: a row's target is a slot only an earlier
// row read (rows 0, 2, 3 move 2 to 1, then 3 to 2), as every later row sits
// past it. A row at its depth stays: a chain's path moves nothing.
// PageKVHeads and PageHeadDim: a view's pages (SplashKvAddressing),
// whose rows move as the view's: a key row of HeadDim, its values, its scale.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor, uint PageKVHeads = KVHeads,
          uint PageHeadDim = HeadDim>
inline void splash_path_commit_phase(device const SplashKvPage *page_table, uint path, uint committed,
                                     SplashKvLayer kv, uint head, uint dimension) {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  using Format = SplashKvFormat<CacheElement>;
  constexpr uint Width = Bytes::TokenData / sizeof(typename Format::Stored);
  constexpr uint Scales = Bytes::TokenScale / sizeof(typename Format::Scale);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement, PageKVHeads, PageHeadDim> addressing(kv, head);
  for (uint depth = 0, rows = path; rows; ++depth, rows &= rows - 1) {
    const uint row = ctz(rows);
    if (row == depth)
      continue;
    const uint from = committed + row, to = committed + depth;
    const uint source_place = from % SplashKvPageTokens, target_place = to % SplashKvPageTokens;
    const SplashKvPageTensors<CacheElement> source = addressing.page(page_table[from / SplashKvPageTokens]);
    const SplashKvPageTensors<CacheElement> target = addressing.page(page_table[to / SplashKvPageTokens]);
    if (dimension < Width) {
      target.keys[splash_kv_key_index<KVHeads, Width>(0, 0, target_place, dimension)] =
          source.keys[splash_kv_key_index<KVHeads, Width>(0, 0, source_place, dimension)];
      target.values[splash_kv_value_index<KVHeads, Width, ValuesTokenMajor>(0, 0, target_place, dimension)] =
          source.values[splash_kv_value_index<KVHeads, Width, ValuesTokenMajor>(0, 0, source_place, dimension)];
    }
    if (dimension < Scales) {
      target.key_scales[target_place * Scales + dimension] = source.key_scales[source_place * Scales + dimension];
      target.value_scales[target_place * Scales + dimension] = source.value_scales[source_place * Scales + dimension];
    }
  }
}

// Grid {regions x KV heads, lanes}; paths: each lane's accepted path, as
// acceptance wrote it; page_tables: each lane's page table, a lane table.
#define PAGED_ATTENTION_PATH_COMMIT(Name, Heads, HeadDim, CacheElement, ValuesTokenMajor)                         \
  kernel void Name(device const uint *paths [[buffer(0)]],                                                       \
                   constant SplashKvPathCommitParams &params [[buffer(1)]],                                      \
                   constant ulong *page_tables [[buffer(2)]],                                                    \
                   uint2 group [[threadgroup_position_in_grid]],                                                 \
                   uint thread_index [[thread_index_in_threadgroup]]) {                                          \
    using Bytes = SplashKvPageBytes<Heads, HeadDim, CacheElement>;                                               \
    const uint lane = group.y;                                                                                   \
    splash_path_commit_phase<Heads, HeadDim, CacheElement, ValuesTokenMajor>(                                    \
        splash_lane_buffer<const SplashKvPage>(page_tables, lane), paths[lane],                                  \
        params.committed_tokens[lane],                                                                           \
        splash_kv_layer(params.extent_pages, Bytes::Data, Bytes::Scale, group.x / Heads), group.x % Heads,       \
        thread_index);                                                                                           \
  }

// The commit of a view's regions (kv::Layout::baseView): Heads
// heads of HeadDim in pages of PageHeads heads of PageHeadDim, each region
// placed by the pages' bytes. Grid {regions x Heads, lanes}, a threadgroup of
// HeadDim threads.
#define PAGED_ATTENTION_PATH_COMMIT_VIEW(Name, Heads, HeadDim, PageHeads, PageHeadDim, CacheElement)                 \
  kernel void Name(device const uint *paths [[buffer(0)]],                                                           \
                   constant SplashKvPathCommitParams &params [[buffer(1)]],                                          \
                   constant ulong *page_tables [[buffer(2)]],                                                        \
                   uint2 group [[threadgroup_position_in_grid]],                                                     \
                   uint thread_index [[thread_index_in_threadgroup]]) {                                              \
    using Bytes = SplashKvPageBytes<PageHeads, PageHeadDim, CacheElement>;                                           \
    const uint lane = group.y;                                                                                       \
    splash_path_commit_phase<Heads, HeadDim, CacheElement, false, PageHeads, PageHeadDim>(                           \
        splash_lane_buffer<const SplashKvPage>(page_tables, lane), paths[lane],                                      \
        params.committed_tokens[lane],                                                                               \
        splash_kv_layer(params.extent_pages, Bytes::Data, Bytes::Scale, group.x / Heads), group.x % Heads,           \
        thread_index);                                                                                               \
  }
