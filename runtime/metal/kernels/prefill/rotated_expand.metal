#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_packed.h"

// A KV head's page as INT8 levels, so that INT8's chunk kernels read a rotated format's 4-bit codes. A threadgroup per
// KV head and page, of a thread per dimension.
inline char4 splash_kv_levels(uint codes, uint shift, int4 factors) {
  const int4 code = (int4(uint4(codes >> shift, codes >> (shift + 8), codes >> (shift + 16), codes >> (shift + 24)) << 28)) >> 28;
  return char4((code * factors + 4) >> 3);
}

kernel void attention_rotated_expand(device const SplashKvPage *pool_table [[buffer(0)]],
                                     device uchar *stage [[buffer(1)]],
                                     constant SplashKvExpandParams &p [[buffer(2)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint thread_index [[thread_index_in_threadgroup]]) {
  constexpr uint N = SplashKvPageTokens;
  const uint D = p.head_dimension, head = group.x, page = p.first_page + group.y;
  const SplashKvPage pool = pool_table[page];
  const uint from_index = splash_kv_page_index(pool), to_index = page % p.stage_pages;
  const ulong base = (reinterpret_cast<ulong>(stage) + p.table_bytes + SPLASH_KV_PAGE_INDEX_MASK) &
                     ~ulong(SPLASH_KV_PAGE_INDEX_MASK);
  if (head == 0 && thread_index == 0)
    reinterpret_cast<device SplashKvPage *>(stage)[page] = base | to_index;
  const uint groups = D / SplashKvCodeGroup;
  const uint key_head = N * (p.key_bits == 8 ? D : D / 2 + groups), value_head = N * (p.value_bits == 8 ? D : D / 2 + groups);
  const uint scale_head = N * sizeof(float), level_head = N * D;
  const uint H = p.kv_heads;
  device const uchar *region = splash_kv_extent(pool, from_index) + p.pool.offset;
  const auto source = [&](uint tensor, uint bytes) {
    return region + splash_kv_offset(p.pool.extent_pages, H * key_head, H * value_head, H * scale_head, 0, tensor,
                                     from_index) + head * bytes;
  };
  const auto target = [&](uint tensor, uint bytes) {
    return reinterpret_cast<device uchar *>(base) +
           splash_kv_offset(p.stage_pages, H * level_head, H * scale_head, 0, tensor, to_index) + head * bytes;
  };
  device const uchar *keys = source(SPLASH_KV_KEYS, key_head), *values = source(SPLASH_KV_VALUES, value_head);
  device uchar *key_levels = target(SPLASH_KV_KEYS, level_head), *value_levels = target(SPLASH_KV_VALUES, level_head);
  if (thread_index < N / 4) {
    for (uint tensor = SPLASH_KV_KEY_SCALES; tensor <= SPLASH_KV_VALUE_SCALES; tensor += 2)
      reinterpret_cast<device uint4 *>(target(tensor, scale_head))[thread_index] =
          reinterpret_cast<device const uint4 *>(source(tensor, scale_head))[thread_index];
  }
  // A thread takes 32 levels of each plane.
  if (p.key_bits == 8) {
    for (uint i = 0; i < 2; ++i)
      reinterpret_cast<device uint4 *>(key_levels)[2 * thread_index + i] =
          reinterpret_cast<device const uint4 *>(keys)[2 * thread_index + i];
  } else {
    // 32 dimensions of a token, one group.
    const uint4 codes = reinterpret_cast<device const uint4 *>(keys)[thread_index];
    const int4 factor = int(reinterpret_cast<device const char *>(keys + N * D / 2)[thread_index]);
    for (uint i = 0; i < 4; ++i) {
      const char4 low = splash_kv_levels(codes[i], 0, factor), high = splash_kv_levels(codes[i], 4, factor);
      reinterpret_cast<device char4 *>(key_levels)[8 * thread_index + 2 * i] = char4(low.x, high.x, low.y, high.y);
      reinterpret_cast<device char4 *>(key_levels)[8 * thread_index + 2 * i + 1] = char4(low.z, high.z, low.w, high.w);
    }
  }
  if (p.value_bits == 8) {
    for (uint i = 0; i < 2; ++i)
      reinterpret_cast<device uint4 *>(value_levels)[2 * thread_index + i] =
          reinterpret_cast<device const uint4 *>(values)[2 * thread_index + i];
  } else {
    // 16 tokens of a pair of dimensions.
    const uint pair = thread_index / 2, token = thread_index % 2 * 16;
    const uint4 codes = reinterpret_cast<device const uint4 *>(values)[thread_index];
    const uint4 words = *reinterpret_cast<device const uint4 *>(values + N * D / 2 +
                                                                2 * pair / SplashKvCodeGroup * N + token);
    device char4 *low = reinterpret_cast<device char4 *>(value_levels + 2 * pair * N + token);
    device char4 *high = reinterpret_cast<device char4 *>(value_levels + (2 * pair + 1) * N + token);
    for (uint i = 0; i < 4; ++i) {
      const int4 factors = int4(as_type<char4>(words[i]));
      low[i] = splash_kv_levels(codes[i], 0, factors);
      high[i] = splash_kv_levels(codes[i], 4, factors);
    }
  }
}
