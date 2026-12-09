#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_packed.h"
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
// byte, or for a rotated format's each thread an element of each plane (a
// dimension, or a 4- or 5-bit plane's two), the first HeadDim / 32 such a
// plane's group factors and 5-bit words, and thread 0 the scales. Rows move in order of depth: a row's target is a slot only an earlier
// row read (rows 0, 2, 3 move 2 to 1, then 3 to 2), as every later row sits
// past it. A row at its depth stays: a chain's path moves nothing.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
inline void splash_path_commit_phase(device const SplashKvPage *page_table, uint path, uint committed,
                                     SplashKvLayer kv, uint head, uint dimension) {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, head);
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
    } else if constexpr (SplashKvPlanes<CacheElement>::Rotated) {
      using Planes = SplashKvPlanes<CacheElement>;
      // A plane's elements a token, two dimensions a byte at 4 or 5 bits.
      constexpr uint KeyDim = Planes::KeyBits < 8 ? HeadDim / 2 : HeadDim;
      constexpr uint ValueDim = Planes::ValueBits < 8 ? HeadDim / 2 : HeadDim;
      if (dimension < KeyDim)
        target.keys[splash_kv_key_index<KVHeads, KeyDim>(0, 0, target_place, dimension)] =
            source.keys[splash_kv_key_index<KVHeads, KeyDim>(0, 0, source_place, dimension)];
      if (dimension < ValueDim)
        target.values[splash_kv_value_index<KVHeads, ValueDim, ValuesTokenMajor>(0, 0, target_place, dimension)] =
            source.values[splash_kv_value_index<KVHeads, ValueDim, ValuesTokenMajor>(0, 0, source_place, dimension)];
      // A grouped plane's factors of the row's groups, and a 5-bit one's
      // words of fifth bits (kv_packed.h): a thread a group.
      if (dimension < HeadDim / SplashKvCodeGroup) {
        const uint group = dimension * SplashKvCodeGroup;
        if constexpr (splash_kv_grouped<CacheElement, false>()) {
          const uint to = splash_kv_packed_factor_index<HeadDim, true>(target_place, group);
          const uint from = splash_kv_packed_factor_index<HeadDim, true>(source_place, group);
          splash_kv_factors<HeadDim, Planes::KeyBits>(target.keys)[to] =
              splash_kv_factors<HeadDim, Planes::KeyBits>(source.keys)[from];
          if constexpr (Planes::KeyBits == 5)
            splash_kv_q5_highs<HeadDim>(target.keys)[to] = splash_kv_q5_highs<HeadDim>(source.keys)[from];
        }
        if constexpr (splash_kv_grouped<CacheElement, true>())
          splash_kv_factors<HeadDim, Planes::ValueBits>(target.values)[splash_kv_packed_factor_index<HeadDim,
                                                                                                     ValuesTokenMajor>(
              target_place, group)] =
              splash_kv_factors<HeadDim, Planes::ValueBits>(source.values)[splash_kv_packed_factor_index<
                  HeadDim, ValuesTokenMajor>(source_place, group)];
      }
      if (dimension == 0) {
        target.key_scales[splash_q8_scale_index<KVHeads>(0, 0, target_place)] =
            source.key_scales[splash_q8_scale_index<KVHeads>(0, 0, source_place)];
        target.value_scales[splash_q8_scale_index<KVHeads>(0, 0, target_place)] =
            source.value_scales[splash_q8_scale_index<KVHeads>(0, 0, source_place)];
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
        splash_kv_layer_of<Bytes>(params.extent_pages, group.x / Heads), group.x % Heads,                         \
        thread_index);                                                                                           \
  }
