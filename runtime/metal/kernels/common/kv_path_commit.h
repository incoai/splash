#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"

// A decode step's q/k projection writes every row it holds into its page
// slot (splash_store_kv_slot, attention_qkv_prepare.h), a lane's at the
// slots of its rows of its block; its commit here moves the accepted path's
// rows to the slots of their depths, and the rows past them stay unreachable
// until the next command starting at the same logical position overwrites
// them.

// Moves a lane's accepted path's K/V of one KV head of one layer region
// (SplashKvPathCommitParams): its row at depth k from the slot of its row to
// that of its depth, a threadgroup of HeadDim threads per (region and KV
// head, lane): each thread one dimension of every row it moves and thread 0
// an INT8 page's scales, or for NVFP4's token-major rows each of the first
// HeadDim / 2 threads a byte of codes and of the first HeadDim / 16 a scale
// byte. Rows move in order of depth: a row's target is a slot only an earlier
// row read (rows 0, 2, 3 move 2 to 1, then 3 to 2), as every later row sits
// past it. A row at its depth stays: a chain's path moves nothing.
// PageKVHeads and PageHeadDim: a view's pages (SplashKvAddressing),
// whose rows move as the view's: a key row of HeadDim, its values, its scale.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor, uint PageKVHeads = KVHeads,
          uint PageHeadDim = HeadDim>
inline void splash_path_commit_phase(device const SplashKvPage *page_table, uint path, uint committed,
                                     SplashKvLayer kv, uint head, uint dimension) {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement, PageKVHeads, PageHeadDim> addressing(kv, head);
  for (uint depth = 0, rows = path; rows; ++depth, rows &= rows - 1) {
    const uint row = ctz(rows);
    if (row == depth)
      continue;
    const uint from = committed + row, to = committed + depth;
    const uint source_place = from % SplashKvPageTokens, target_place = to % SplashKvPageTokens;
    const SplashKvPageTensors<CacheElement> source = addressing.page(page_table[from / SplashKvPageTokens]);
    const SplashKvPageTensors<CacheElement> target = addressing.page(page_table[to / SplashKvPageTokens]);
    if constexpr (is_same<CacheElement, SplashKvNvfp4>::value) {
      static_assert(ValuesTokenMajor, "NVFP4 pages hold token-major values");
      if (dimension < Bytes::TokenData) {
        target.keys[ulong(target_place) * Bytes::TokenData + dimension] =
            source.keys[ulong(source_place) * Bytes::TokenData + dimension];
        target.values[ulong(target_place) * Bytes::TokenData + dimension] =
            source.values[ulong(source_place) * Bytes::TokenData + dimension];
      }
      if (dimension < Bytes::TokenScale) {
        target.key_scales[ulong(target_place) * Bytes::TokenScale + dimension] =
            source.key_scales[ulong(source_place) * Bytes::TokenScale + dimension];
        target.value_scales[ulong(target_place) * Bytes::TokenScale + dimension] =
            source.value_scales[ulong(source_place) * Bytes::TokenScale + dimension];
      }
    } else {
      static_assert(splash_kv_element_per_dimension<CacheElement>(), "a format of one element a dimension");
      target.keys[splash_kv_key_index<KVHeads, HeadDim>(0, 0, target_place, dimension)] =
          source.keys[splash_kv_key_index<KVHeads, HeadDim>(0, 0, source_place, dimension)];
      target.values[splash_kv_value_index<KVHeads, HeadDim, ValuesTokenMajor>(0, 0, target_place, dimension)] =
          source.values[splash_kv_value_index<KVHeads, HeadDim, ValuesTokenMajor>(0, 0, source_place, dimension)];
      if constexpr (SplashKvFormat<CacheElement>::TokenScales) {
        if (dimension == 0) {
          target.key_scales[splash_q8_scale_index<KVHeads>(0, 0, target_place)] =
              source.key_scales[splash_q8_scale_index<KVHeads>(0, 0, source_place)];
          target.value_scales[splash_q8_scale_index<KVHeads>(0, 0, target_place)] =
              source.value_scales[splash_q8_scale_index<KVHeads>(0, 0, source_place)];
        }
      }
    }
  }
}

// Grid {regions x KV heads, lanes}; paths: each lane's accepted path, as
// acceptance wrote it.
#define PAGED_ATTENTION_PATH_COMMIT(Name, Heads, HeadDim, CacheElement, ValuesTokenMajor)                         \
  kernel void Name(device const SplashKvPage *page_table0 [[buffer(0)]],                                         \
                   device const SplashKvPage *page_table1 [[buffer(1)]],                                         \
                   device const SplashKvPage *page_table2 [[buffer(2)]],                                         \
                   device const SplashKvPage *page_table3 [[buffer(3)]], device const SplashKvPage *page_table4 [[buffer(4)]], device const SplashKvPage *page_table5 [[buffer(5)]], device const SplashKvPage *page_table6 [[buffer(6)]], device const SplashKvPage *page_table7 [[buffer(7)]],                                         \
                   device const uint *paths [[buffer(8)]],                                                       \
                   constant SplashKvPathCommitParams &params [[buffer(9)]],                                      \
                   uint2 group [[threadgroup_position_in_grid]],                                                 \
                   uint thread_index [[thread_index_in_threadgroup]]) {                                          \
    using Bytes = SplashKvPageBytes<Heads, HeadDim, CacheElement>;                                               \
    const uint lane = group.y;                                                                                   \
    splash_path_commit_phase<Heads, HeadDim, CacheElement, ValuesTokenMajor>(                                    \
        SPLASH_LANE_BINDING(lane, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, page_table6, page_table7), paths[lane],              \
        params.committed_tokens[lane],                                                                           \
        splash_kv_layer(params.extent_pages, Bytes::Data, Bytes::Scale, group.x / Heads), group.x % Heads,       \
        thread_index);                                                                                           \
  }

// The commit of a view's regions (kv::Layout::baseView): Heads
// heads of HeadDim in pages of PageHeads heads of PageHeadDim, each region
// placed by the pages' bytes. Grid {regions x Heads, lanes}, a threadgroup of
// HeadDim threads.
#define PAGED_ATTENTION_PATH_COMMIT_VIEW(Name, Heads, HeadDim, PageHeads, PageHeadDim, CacheElement)                 \
  kernel void Name(device const SplashKvPage *page_table0 [[buffer(0)]], device const SplashKvPage *page_table1 [[buffer(1)]], device const SplashKvPage *page_table2 [[buffer(2)]], device const SplashKvPage *page_table3 [[buffer(3)]], device const SplashKvPage *page_table4 [[buffer(4)]], device const SplashKvPage *page_table5 [[buffer(5)]], device const SplashKvPage *page_table6 [[buffer(6)]], device const SplashKvPage *page_table7 [[buffer(7)]],                                   \
                   device const uint *paths [[buffer(8)]],                                     \
                   constant SplashKvPathCommitParams &params [[buffer(9)]],                    \
                   uint2 group [[threadgroup_position_in_grid]],                                                     \
                   uint thread_index [[thread_index_in_threadgroup]]) {                                              \
    using Bytes = SplashKvPageBytes<PageHeads, PageHeadDim, CacheElement>;                                           \
    const uint lane = group.y;                                                                                       \
    splash_path_commit_phase<Heads, HeadDim, CacheElement, false, PageHeads, PageHeadDim>(                           \
        SPLASH_LANE_BINDING(lane, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, page_table6, page_table7), paths[lane],                               \
        params.committed_tokens[lane],                                                                               \
        splash_kv_layer(params.extent_pages, Bytes::Data, Bytes::Scale, group.x / Heads), group.x % Heads,           \
        thread_index);                                                                                               \
  }
