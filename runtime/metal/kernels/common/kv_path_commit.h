#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_packed.h"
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
// byte for 4-bit pages), and the first threads also copy a scale apiece; for
// a rotated format's each thread an element of each plane (a dimension, or a
// 4-bit plane's two), the first HeadDim / 32 such a plane's group factors,
// and thread 0 the scales.
// Rows move in order of depth: a row's target is a slot only an earlier
// row read (rows 0, 2, 3 move 2 to 1, then 3 to 2), as every later row sits
// past it. A row at its depth stays: a chain's path moves nothing.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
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
    if constexpr (SplashKvPlanes<CacheElement>::Rotated) {
      using Planes = SplashKvPlanes<CacheElement>;
      // A plane's elements a token, two dimensions a byte at 4 bits.
      constexpr uint KeyDim = Planes::KeyBits < 8 ? HeadDim / 2 : HeadDim;
      constexpr uint ValueDim = Planes::ValueBits < 8 ? HeadDim / 2 : HeadDim;
      if (dimension < KeyDim)
        target.keys[splash_kv_key_index<KVHeads, KeyDim>(0, 0, target_place, dimension)] =
            source.keys[splash_kv_key_index<KVHeads, KeyDim>(0, 0, source_place, dimension)];
      if (dimension < ValueDim)
        target.values[splash_kv_value_index<KVHeads, ValueDim, ValuesTokenMajor>(0, 0, target_place, dimension)] =
            source.values[splash_kv_value_index<KVHeads, ValueDim, ValuesTokenMajor>(0, 0, source_place, dimension)];
      // A grouped plane's factors of the row's groups (kv_packed.h): a
      // thread a group.
      if (dimension < HeadDim / SplashKvCodeGroup) {
        const uint group = dimension * SplashKvCodeGroup;
        if constexpr (splash_kv_grouped<CacheElement, false>()) {
          const uint to = splash_kv_packed_factor_index<HeadDim, true>(target_place, group);
          const uint from = splash_kv_packed_factor_index<HeadDim, true>(source_place, group);
          splash_kv_factors<HeadDim, Planes::KeyBits>(target.keys)[to] =
              splash_kv_factors<HeadDim, Planes::KeyBits>(source.keys)[from];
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
        splash_kv_layer_of<Bytes>(params.extent_pages, group.x / Heads), group.x % Heads,                         \
        thread_index);                                                                                           \
  }
