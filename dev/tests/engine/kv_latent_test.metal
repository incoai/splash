#include "metal/kernels/common/kv_latent.h"

// The shared key-value latent row's store and readers as a test drives them,
// for each format of one width for keys and values (SPLASH_KV_LATENT_FORMATS)
// at a 576-wide key: a threadgroup of one simdgroup per token. The store
// takes the token's 512 latent values (fp32) and 64 RoPE values (bf16) into
// its row through the production store (splash_kv_latent_store); the read
// gives back each latent value as the readers see it, its levels times its
// scale, rotated back for a rotated format (splash_kv_latent_rotate), and the
// RoPE part. Bindings: latent, RoPE part, rows.
constant constexpr uint SplashTestLatent = 512;

template <typename CacheElement>
inline void splash_test_latent_store(device const float *latent, device const bfloat *rope, device uchar *rows,
                                     uint token, uint lane) {
  using Row = SplashKvLatentRow<CacheElement, SplashTestLatent>;
  constexpr uint Values = SplashTestLatent / 32;
  float x[Values];
  for (uint i = 0; i < Values; ++i) x[i] = latent[ulong(token) * SplashTestLatent + Values * lane + i];
  device uchar *row = rows + ulong(token) * Row::Bytes;
  splash_kv_latent_store<CacheElement, SplashTestLatent>(row, x, lane);
  for (uint i = lane; i < SPLASH_KV_LATENT_ROPE; i += 32)
    splash_kv_latent_rope<CacheElement, SplashTestLatent>(row)[i] = rope[ulong(token) * SPLASH_KV_LATENT_ROPE + i];
}

template <typename CacheElement>
inline void splash_test_latent_read(device const uchar *rows, device float *latent, device bfloat *rope, uint token,
                                    uint lane) {
  using Row = SplashKvLatentRow<CacheElement, SplashTestLatent>;
  constexpr uint Values = SplashTestLatent / 32;
  device const uchar *row = rows + ulong(token) * Row::Bytes;
  float x[Values];
  for (uint i = 0; i < Values; i += 4) {
    const uint d = Values * lane + i;
    const char4 levels = splash_kv_latent_levels<CacheElement, SplashTestLatent>(row, d);
    const float scale = splash_kv_latent_scale<CacheElement, SplashTestLatent>(row, d);
    for (uint j = 0; j < 4; ++j) x[i + j] = float(levels[j]) * scale;
  }
  if constexpr (Row::Format::Rotated) splash_kv_latent_rotate<SplashTestLatent, true>(x, lane);
  for (uint i = 0; i < Values; ++i) latent[ulong(token) * SplashTestLatent + Values * lane + i] = x[i];
  for (uint i = lane; i < SPLASH_KV_LATENT_ROPE; i += 32)
    rope[ulong(token) * SPLASH_KV_LATENT_ROPE + i] = splash_kv_latent_rope<CacheElement, SplashTestLatent>(row)[i];
}

#define SPLASH_TEST_LATENT(Format, CacheElement, ...)                                                          \
  kernel void test_latent_store_##Format(device const float *latent [[buffer(0)]],                             \
                                         device const bfloat *rope [[buffer(1)]], device uchar *rows [[buffer(2)]], \
                                         uint token [[threadgroup_position_in_grid]],                          \
                                         uint lane [[thread_index_in_simdgroup]]) {                            \
    splash_test_latent_store<CacheElement>(latent, rope, rows, token, lane);                                   \
  }                                                                                                             \
  kernel void test_latent_read_##Format(device const uchar *rows [[buffer(0)]], device float *latent [[buffer(1)]], \
                                        device bfloat *rope [[buffer(2)]],                                     \
                                        uint token [[threadgroup_position_in_grid]],                           \
                                        uint lane [[thread_index_in_simdgroup]]) {                             \
    splash_test_latent_read<CacheElement>(rows, latent, rope, token, lane);                                    \
  }
SPLASH_KV_LATENT_FORMATS(SPLASH_TEST_LATENT, )
#undef SPLASH_TEST_LATENT
