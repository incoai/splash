#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_table.h"

// Moves each accepted row's K/V from the slot of its row to that of its depth, in
// order of depth: a target is a slot only an earlier row read.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor,
          bool InBlocks = splash_kv_in_blocks<CacheElement, ValuesTokenMajor>()>
inline void splash_path_commit_phase(device const SplashKvPage *page_table, uint path, uint committed,
                                     SplashKvLayer kv, uint head, uint dimension) {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  using Format = SplashKvFormat<CacheElement>;
  constexpr uint Width = Bytes::TokenData / sizeof(typename Format::Stored);
  constexpr uint Scales = Bytes::TokenScale / sizeof(typename Format::Scale);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, head);
  for (uint depth = 0, rows = path; rows; ++depth, rows &= rows - 1) {
    const uint row = ctz(rows);
    if (row == depth)
      continue;
    const uint from = committed + row, to = committed + depth;
    const uint source_place = from % SplashKvPageTokens, target_place = to % SplashKvPageTokens;
    const SplashKvPageTensors<CacheElement> source = addressing.page(page_table[from / SplashKvPageTokens]);
    const SplashKvPageTensors<CacheElement> target = addressing.page(page_table[to / SplashKvPageTokens]);
    if (dimension < Width) {
      target.keys[splash_kv_key_index<Width, InBlocks>(target_place, dimension)] =
          source.keys[splash_kv_key_index<Width, InBlocks>(source_place, dimension)];
      target.values[splash_kv_value_index<Width, ValuesTokenMajor, InBlocks>(target_place, dimension)] =
          source.values[splash_kv_value_index<Width, ValuesTokenMajor, InBlocks>(source_place, dimension)];
    }
    if (dimension < Scales) {
      target.key_scales[target_place * Scales + dimension] = source.key_scales[source_place * Scales + dimension];
      target.value_scales[target_place * Scales + dimension] = source.value_scales[source_place * Scales + dimension];
    }
  }
}

// Grid {regions x KV heads, lanes}; the last arguments are splash_path_commit_phase's order of values.
#define PAGED_ATTENTION_PATH_COMMIT(Name, Heads, HeadDim, CacheElement, ...)                                     \
  kernel void Name(device const uint *paths [[buffer(0)]],                                                       \
                   constant SplashKvPathCommitParams &params [[buffer(1)]],                                      \
                   constant ulong *page_tables [[buffer(2)]],                                                    \
                   uint2 group [[threadgroup_position_in_grid]],                                                 \
                   uint thread_index [[thread_index_in_threadgroup]]) {                                          \
    using Bytes = SplashKvPageBytes<Heads, HeadDim, CacheElement>;                                               \
    const uint lane = group.y;                                                                                   \
    splash_path_commit_phase<Heads, HeadDim, CacheElement, __VA_ARGS__>(                                         \
        splash_lane_buffer<const SplashKvPage>(page_tables, lane), paths[lane],                                  \
        params.committed_tokens[lane],                                                                           \
        splash_kv_layer(params.extent_pages, Bytes::Data, Bytes::Scale, group.x / Heads), group.x % Heads,       \
        thread_index);                                                                                           \
  }
