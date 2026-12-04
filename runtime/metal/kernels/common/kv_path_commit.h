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
// that of its depth, each thread one element of every row it moves (a
// dimension, or a 4- or 5-bit tensor's two, and the first HeadDim / 32
// threads such a tensor's group factors and 5-bit words; threads past a row's elements move none), a
// threadgroup of HeadDim threads per (region and KV head, lane), and thread 0
// a quantized page's scales. Rows move in order of depth: a row's target is a
// slot only an earlier row read (rows 0, 2, 3 move 2 to 1, then 3 to 2), as
// every later row sits past it. A row at its depth stays: a chain's path
// moves nothing.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
inline void splash_path_commit_phase(device const SplashKvPage *page_table, uint path, uint committed,
                                     SplashKvLayer kv, uint head, uint dimension) {
  using Addressing = SplashKvAddressing<KVHeads, HeadDim, CacheElement>;
  const Addressing addressing(kv, head);
  for (uint depth = 0, rows = path; rows; ++depth, rows &= rows - 1) {
    const uint row = ctz(rows);
    if (row == depth)
      continue;
    const uint from = committed + row, to = committed + depth;
    const uint source_place = from % SplashKvPageTokens, target_place = to % SplashKvPageTokens;
    const SplashKvPageTensors<CacheElement> source = addressing.page(page_table[from / SplashKvPageTokens]);
    const SplashKvPageTensors<CacheElement> target = addressing.page(page_table[to / SplashKvPageTokens]);
    if (dimension < Addressing::KeyDim)
      target.keys[splash_kv_key_index<KVHeads, Addressing::KeyDim>(0, 0, target_place, dimension)] =
          source.keys[splash_kv_key_index<KVHeads, Addressing::KeyDim>(0, 0, source_place, dimension)];
    if (dimension < Addressing::ValueDim)
      target.values[splash_kv_value_index<KVHeads, Addressing::ValueDim, ValuesTokenMajor>(0, 0, target_place,
                                                                                            dimension)] =
          source.values[splash_kv_value_index<KVHeads, Addressing::ValueDim, ValuesTokenMajor>(0, 0, source_place,
                                                                                                dimension)];
    // A 4- or 5-bit tensor's factors of the row's groups, and a 5-bit one's
    // words of fifth bits (kv_packed.h): a thread a group.
    using Format = SplashKvFormat<CacheElement>;
    if constexpr (Addressing::KeySlab != Addressing::KeyDim) {
      if (dimension < HeadDim / SplashKvCodeGroup) {
        const uint to_group = splash_kv_packed_factor_index<HeadDim, true>(target_place, dimension * SplashKvCodeGroup);
        const uint from_group = splash_kv_packed_factor_index<HeadDim, true>(source_place, dimension * SplashKvCodeGroup);
        splash_kv_factors<HeadDim, Format::KeyBits>(target.keys)[to_group] =
            splash_kv_factors<HeadDim, Format::KeyBits>(source.keys)[from_group];
        if constexpr (Format::KeyBits == 5)
          splash_kv_q5_highs<HeadDim>(target.keys)[to_group] = splash_kv_q5_highs<HeadDim>(source.keys)[from_group];
      }
    }
    if constexpr (Addressing::ValueSlab != Addressing::ValueDim) {
      if (dimension < HeadDim / SplashKvCodeGroup)
        splash_kv_factors<HeadDim, Format::ValueBits>(target.values)[splash_kv_packed_factor_index<HeadDim, ValuesTokenMajor>(
            target_place, dimension * SplashKvCodeGroup)] =
            splash_kv_factors<HeadDim, Format::ValueBits>(source.values)[splash_kv_packed_factor_index<HeadDim, ValuesTokenMajor>(
                source_place, dimension * SplashKvCodeGroup)];
    }
    if constexpr (SplashKvFormat<CacheElement>::Quantized) {
      if (dimension == 0) {
        target.key_scales[splash_q8_scale_index<KVHeads>(0, 0, target_place)] =
            source.key_scales[splash_q8_scale_index<KVHeads>(0, 0, source_place)];
        target.value_scales[splash_q8_scale_index<KVHeads>(0, 0, target_place)] =
            source.value_scales[splash_q8_scale_index<KVHeads>(0, 0, source_place)];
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
        splash_kv_layer(params.extent_pages, Bytes::Keys, Bytes::Values, Bytes::Scale, group.x / Heads), group.x % Heads,       \
        thread_index);                                                                                           \
  }
