#include "metal/abi/Hy4Indexer.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_latent.h"

#include <metal_stdlib>
using namespace metal;

kernel void hy4_cache_positions(device uint *out [[buffer(0)]], device const SplashLaneRows *lanes [[buffer(1)]],
                                device uint *counts [[buffer(2)]], constant Hy4CacheParams &p [[buffer(3)]],
                                uint2 i [[thread_position_in_grid]], uint2 grid [[threadgroups_per_grid]]) {
  const auto seq = hy4Sequence(p.sequences[i.y], lanes, i.y, p.packed_rows != 0);
  if (i.x < seq.rows) out[seq.row_begin + i.x] = seq.position + i.x;
  if (p.packed_rows && i.y + 1 == grid.y && !i.x) {
    for (uint row = seq.row_begin + seq.rows; row < p.packed_rows; ++row) {
      out[row] = 0;
      counts[row] = 0;
    }
  }
}

// A row's latent into its page: bf16 keys, or a latent row of a format of
// one width for keys and values (kv_latent.h): simdgroup 0 loads its
// HY4_LATENT_WIDTH latent values, 16 a lane, and stores their codes
// (splash_kv_latent_store); threads 32 to 47 copy the RoPE part. The
// caller's threads reach it together.
template <typename CacheElement>
inline void hy4_write_latent(device const bfloat *latents, constant Hy4CacheParams &p,
                            constant ulong *cache, uint lane, uint row, uint position, uint tid) {
  device const SplashKvPage *pages = reinterpret_cast<device const SplashKvPage *>(cache[lane]);
  position += p.position_offset;
  const auto entry = pages[position / SplashKvPageTokens];
  const uint page = splash_kv_page_index(entry);
  device const bfloat *latent = latents + ulong(row) * HY4_KEY_WIDTH;
  if constexpr (is_same<CacheElement, bfloat>::value) {
    if (tid >= HY4_KEY_WIDTH / 4) return;
    device bfloat *base = reinterpret_cast<device bfloat *>(splash_kv_extent(entry, page) + p.kv.offset);
    const ulong i = splash_kv_key_index<1, HY4_KEY_WIDTH>(page, 0, position % SplashKvPageTokens, tid * 4);
    *reinterpret_cast<device bfloat4 *>(base + i) = *reinterpret_cast<device const bfloat4 *>(latent + tid * 4);
  } else {
    using Row = SplashKvLatentRow<CacheElement, HY4_LATENT_WIDTH>;
    constexpr uint Values = HY4_LATENT_WIDTH / 32;
    device uchar *key = splash_kv_extent(entry, page) + p.kv.offset +
                        (ulong(page) * SplashKvPageTokens + position % SplashKvPageTokens) * Row::Bytes;
    if (tid >= 32) {
      if (tid < 32 + HY4_ROPE_WIDTH / 4)
        *reinterpret_cast<device bfloat4 *>(splash_kv_latent_rope<CacheElement, HY4_LATENT_WIDTH>(key) + (tid - 32) * 4) =
            *reinterpret_cast<device const bfloat4 *>(latent + HY4_LATENT_WIDTH + (tid - 32) * 4);
      return;
    }
    float x[Values];
    for (uint i = 0; i < Values; i += 4) {
      const float4 v = float4(*reinterpret_cast<device const bfloat4 *>(latent + Values * tid + i));
      for (uint j = 0; j < 4; ++j) x[i + j] = v[j];
    }
    splash_kv_latent_store<CacheElement, HY4_LATENT_WIDTH>(key, x, tid);
  }
}

// A threadgroup prepares the causal key list of one packed row. Sparse
// layers also write its latent to a keys-only slot before attention reads it.
template <typename CacheElement>
kernel void hy4_cache_keys_of(device const bfloat *latents [[buffer(0)]], device uint *indices [[buffer(1)]],
                           device uint *counts [[buffer(2)]], device const SplashLaneRows *lanes [[buffer(3)]],
                           constant Hy4CacheParams &p [[buffer(4)]], constant ulong *cache [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]]) {
  const auto sequence = hy4Sequence(p.sequences[group.y], lanes, group.y, p.packed_rows != 0);
  if (group.x >= sequence.rows) return;
  const uint row = sequence.row_begin + group.x;
  const uint position = sequence.position + group.x;
  const uint begin = p.window && position + 1 > p.window ? position + 1 - p.window : 0;
  const uint laneBits = group.y << HY4_KEY_LANE_SHIFT;
  if (t == 0) counts[row] = position + 1 - begin;
  device uint *keys = indices + ulong(row) * p.key_stride;
  for (uint pos = begin + t; pos <= position; pos += HY4_REDUCE_THREADS) {
    const uint index = !p.window ? laneBits | (pos + p.position_offset) : pos < sequence.position
                       ? HY4_KEY_RING | laneBits | (pos % p.window)
                       : HY4_KEY_STEP | (sequence.row_begin + pos - sequence.position);
    keys[pos - begin] = index;
  }
  if (!p.window) hy4_write_latent<CacheElement>(latents, p, cache, group.y, row, position, t);
}

// Expand a row's selected groups into ascending per-token keys. The last
// bit names the current group, truncated at the causal position.
template <typename CacheElement>
kernel void hy4_cache_selected_keys_of(device const bfloat *latents [[buffer(0)]], device const uint *mask [[buffer(1)]],
                                    device uint *indices [[buffer(2)]], device uint *counts [[buffer(3)]],
                                    device const SplashLaneRows *lanes [[buffer(4)]], constant Hy4SelectedCacheParams &p [[buffer(5)]],
                                    constant ulong *cache [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.cache.sequences[group.y], lanes, group.y, p.cache.packed_rows != 0);
  if (group.x >= seq.rows) return;
  const uint row = seq.row_begin + group.x, position = seq.position + group.x;
  const uint complete = position / HY4_INDEX_GROUP, words = complete / 32 + 1;
  const uint per = (words + HY4_REDUCE_THREADS - 1) / HY4_REDUCE_THREADS;
  const uint first = min(words, tid * per), end = min(words, first + per);
  device const uint *bits = mask + ulong(row) * p.mask_words;
  uint count = 0;
  for (uint w = first; w < end; ++w) count += popcount(bits[w]);
  threadgroup uint totals[HY4_REDUCE_THREADS / 32];
  uint prefix = simd_prefix_exclusive_sum(count);
  if (lane == 31) totals[sg] = prefix + count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = 0; g < sg; ++g) prefix += totals[g];
  device uint *out = indices + ulong(row) * p.cache.key_stride + prefix * HY4_INDEX_GROUP;
  const uint laneBits = group.y << HY4_KEY_LANE_SHIFT;
  for (uint w = first; w < end; ++w) {
    for (uint live = bits[w]; live; live &= live - 1) {
      const uint start = (w * 32 + ctz(live)) * HY4_INDEX_GROUP;
      for (uint i = 0; i < HY4_INDEX_GROUP && start + i <= position; ++i) *out++ = laneBits | (start + i + p.cache.position_offset);
    }
  }
  if (tid == 0) {
    uint blocks = 0;
    for (uint g = 0; g < HY4_REDUCE_THREADS / 32; ++g) blocks += totals[g];
    counts[row] = (blocks - 1) * HY4_INDEX_GROUP + position % HY4_INDEX_GROUP + 1;
  }
  hy4_write_latent<CacheElement>(latents, p.cache, cache, group.y, row, position, tid);
}

template <typename CacheElement>
kernel void hy4_cache_store_of(device const bfloat *latents [[buffer(0)]],
                            device const uint *retained [[buffer(1)]],
                            device const SplashLaneRows *lanes [[buffer(2)]],
                            constant Hy4CacheParams &p [[buffer(3)]], constant ulong *cache [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const auto seq = hy4Sequence(p.sequences[group.y], lanes, group.y, p.packed_rows != 0);
  const uint rows = p.key_stride ? min(uint(popcount(retained[group.y])), seq.rows) : seq.rows;
  if (group.x < rows)
    hy4_write_latent<CacheElement>(latents, p, cache, group.y, seq.row_begin + group.x, seq.position + group.x, t);
}

// The writing kernels for BF16 pages and for each format of one width for
// keys and values (kv_latent.h SPLASH_KV_LATENT_FORMATS), whose names add
// the format's.
using Hy4CacheKeysKernel = void(device const bfloat *, device uint *, device uint *, device const SplashLaneRows *,
                                constant Hy4CacheParams &, constant ulong *, uint2, uint);
using Hy4CacheSelectedKernel = void(device const bfloat *, device const uint *, device uint *, device uint *,
                                    device const SplashLaneRows *, constant Hy4SelectedCacheParams &,
                                    constant ulong *, uint2, uint, uint, uint);
using Hy4CacheStoreKernel = void(device const bfloat *, device const uint *, device const SplashLaneRows *,
                                 constant Hy4CacheParams &, constant ulong *, uint2, uint);
#define HY4_CACHE_FORMAT(NAME, CacheElement, ...)                                                                 \
  template [[host_name("hy4_cache_keys" NAME)]] kernel Hy4CacheKeysKernel hy4_cache_keys_of<CacheElement>;        \
  template [[host_name("hy4_cache_selected_keys" NAME)]] kernel Hy4CacheSelectedKernel                            \
      hy4_cache_selected_keys_of<CacheElement>;                                                                   \
  template [[host_name("hy4_cache_store" NAME)]] kernel Hy4CacheStoreKernel hy4_cache_store_of<CacheElement>;
#define HY4_CACHE_QUANTIZED(name, CacheElement, ...) HY4_CACHE_FORMAT("_" #name, CacheElement)
HY4_CACHE_FORMAT("", bfloat)
SPLASH_KV_LATENT_FORMATS(HY4_CACHE_QUANTIZED)
#undef HY4_CACHE_QUANTIZED
#undef HY4_CACHE_FORMAT

// The first HY4_LATENT_WIDTH values of each of p.x lines of p.y values in a
// rotated format's rotation (kv_latent.h splash_kv_latent_rotate), or rotated
// back with Inverse: the absorbed queries and DFly2's step latents before a
// latent attention over its pages, and its output after. A simdgroup a line,
// 16 values a lane. Instantiated for each way of the formats (kv_paging.h
// SPLASH_KV_ROTATIONS) but the one that stores values as they are.
template <typename T, bool Inverse>
kernel void hy4_latent_rotate(device T *lines [[buffer(0)]], constant uint2 &p [[buffer(1)]],
                              uint line [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint Values = HY4_LATENT_WIDTH / 32;
  if (line >= p.x) return;
  device T *at = lines + ulong(line) * p.y + Values * lane;
  float x[Values];
  for (uint i = 0; i < Values; ++i) x[i] = float(at[i]);
  splash_kv_latent_rotate<HY4_LATENT_WIDTH, Inverse>(x, lane);
  for (uint i = 0; i < Values; ++i) at[i] = T(x[i]);
}
#define HY4_LATENT_ROTATIONS_false(name)
#define HY4_LATENT_ROTATIONS_true(name)                                                                           \
  template [[host_name("hy4_latent_" #name "rotate_bf16")]] kernel void hy4_latent_rotate<bfloat, false>(          \
      device bfloat *, constant uint2 &, uint, uint);                                                             \
  template [[host_name("hy4_latent_" #name "unrotate_bf16")]] kernel void hy4_latent_rotate<bfloat, true>(         \
      device bfloat *, constant uint2 &, uint, uint);                                                             \
  template [[host_name("hy4_latent_" #name "unrotate_f32")]] kernel void hy4_latent_rotate<float, true>(           \
      device float *, constant uint2 &, uint, uint);
#define HY4_LATENT_ROTATIONS(name, Rotated, ...) HY4_LATENT_ROTATIONS_##Rotated(name)
SPLASH_KV_ROTATIONS(HY4_LATENT_ROTATIONS)
#undef HY4_LATENT_ROTATIONS
#undef HY4_LATENT_ROTATIONS_true
#undef HY4_LATENT_ROTATIONS_false

kernel void hy4_cache_ring_update(device const bfloat *latents [[buffer(0)]],
                                  device const uint *retained [[buffer(1)]], device const SplashLaneRows *lanes [[buffer(2)]],
                                  constant Hy4CacheParams &p [[buffer(3)]], constant ulong *cache [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                  uint2 grid [[threadgroups_per_grid]]) {
  const auto sequence = hy4Sequence(p.sequences[group.y], lanes, group.y, p.packed_rows != 0);
  const uint rows = p.key_stride ? min(uint(popcount(retained[group.y])), sequence.rows) : sequence.rows;
  const uint last = sequence.position + rows - min(rows, 1u);
  const uint slot = group.x, back = (last + p.window - slot) % p.window;
  const bool from_step = rows && last >= back && last - back >= sequence.position;
  if (!from_step && sequence.update_in_place) return;
  device const bfloat *ring = reinterpret_cast<device const bfloat *>(cache[group.y]);
  device bfloat *dest = reinterpret_cast<device bfloat *>(cache[grid.y + group.y]);
  const uint source_row = sequence.row_begin + last - back - sequence.position;
  device const bfloat *src = from_step ? latents + ulong(source_row) * HY4_KEY_WIDTH : ring + ulong(slot) * HY4_KEY_WIDTH;
  *reinterpret_cast<device bfloat4 *>(dest + ulong(slot) * HY4_KEY_WIDTH + t * 4) =
      *reinterpret_cast<device const bfloat4 *>(src + t * 4);
}

// Prepare the teacher-forced MTP input for every row, and retain the trunk's
// last accepted hidden row to seed the next cycle (or the next cache load).
kernel void hy4_mtp_commit_hidden(device const bfloat *hidden [[buffer(0)]],
                                  device const bfloat *previous [[buffer(1)]],
                                  device bfloat *next [[buffer(2)]],
                                  device const SplashLaneRows *lanes [[buffer(3)]],
                                  device const uint *retained [[buffer(4)]],
                                  device bfloat *input [[buffer(5)]],
                                  constant uint2 &p [[buffer(6)]],
                                  uint2 tid [[thread_position_in_grid]]) {
  const uint width = p.x, lane = p.y;
  const auto rows = lanes[lane];
  const uint count = min(uint(popcount(retained[lane])), rows.rows);
  if (tid.y < rows.rows) {
    const ulong row = ulong(rows.first + tid.y);
    input[row * width + tid.x] = tid.y ? hidden[(row - 1) * width + tid.x] : previous[tid.x];
  }
  if (!tid.y)
    next[tid.x] = count ? hidden[ulong(rows.first + count - 1) * width + tid.x] : previous[tid.x];
}

kernel void hy4_mtp_tree_token(device const uint *tokens [[buffer(0)]], device uint *tree [[buffer(1)]],
                               constant uint2 &p [[buffer(2)]]) {
  tree[p.y] = tokens[p.x];
}
