#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"

// Stores staged keys [KV head][row][dimension] and values [KV head][dimension][row] as the q/k projection stores its
// own. Group (KV head, row, sequence) stores both of a head's tensors.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
inline void splash_test_staged_store(device const SplashLaneRows *layout, device const bfloat *keys,
                                     device const bfloat *values, device const SplashKvPage *page_table,
                                     constant SplashAttentionParams &params, threadgroup float *maxima, uint3 group,
                                     uint thread_index, uint simd_lane, uint simd_group) {
  const uint head = group.x, row = group.y, s = group.z;
  constant SplashAttentionSequence &sequence = params.sequence[s];
  if (head >= KVHeads || thread_index >= HeadDim || !splash_attention_rows_valid(params, sequence) ||
      row >= sequence.row_bound || row >= splash_attention_rows(layout, params, s).rows)
    return;
  const ulong staged = ulong(sequence.stage_row) * HeadDim;
  const bfloat key = keys[staged + (ulong(head) * sequence.chunk_stride + row) * HeadDim + thread_index];
  const bfloat value = values[staged + (ulong(head) * HeadDim + thread_index) * sequence.chunk_stride + row];
  splash_store_kv_slot<KVHeads, HeadDim, CacheElement, ValuesTokenMajor>(
      splash_store_page(page_table, sequence, row), sequence, params.kv, maxima, head, row, key, value, thread_index,
      simd_lane, simd_group);
}

#define TEST_STAGED_KV_STORE(Name, Heads, HeadDim, CacheElement, ValuesTokenMajor)                              \
  kernel void Name(device const SplashLaneRows *layout [[buffer(0)]], device const bfloat *keys [[buffer(1)]],  \
                   device const bfloat *values [[buffer(2)]],                                                    \
                   constant SplashAttentionParams &params [[buffer(3)]],                                         \
                   constant ulong *page_tables [[buffer(4)]],                                                    \
                   uint3 group [[threadgroup_position_in_grid]],                                                 \
                   uint thread_index [[thread_index_in_threadgroup]],                                            \
                   uint simd_lane [[thread_index_in_simdgroup]],                                                 \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                         \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                                  \
    splash_test_staged_store<Heads, HeadDim, CacheElement, ValuesTokenMajor>(                                    \
        layout, keys, values, splash_attention_page_table(page_tables, params, group.z),                         \
        params, maxima, group, thread_index, simd_lane, simd_group);                                             \
  }
TEST_STAGED_KV_STORE(test_staged_kv_store_q8, 4, 256, int8_t, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_q8_kv2_g8, 2, 256, int8_t, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_bf16, 4, 256, bfloat, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_bf16_kv2_g8, 2, 256, bfloat, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_q8_kv4_d128, 4, 128, int8_t, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_bf16_kv4_d128, 4, 128, bfloat, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_q8_kv2_d128, 2, 128, int8_t, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_bf16_kv2_d128, 2, 128, bfloat, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_q4_kv2_d128, 2, 128, SplashKvQ4, false)
TEST_STAGED_KV_STORE(test_staged_kv_store_q8_kv2_vt, 2, 256, int8_t, true)
TEST_STAGED_KV_STORE(test_staged_kv_store_bf16_kv2_vt, 2, 256, bfloat, true)
TEST_STAGED_KV_STORE(test_staged_kv_store_nvfp4_kv2_vt, 2, 256, SplashKvNvfp4, true)
#undef TEST_STAGED_KV_STORE

// 1-simdgroup-per-head variant exercising splash_store_kv_slot_simd directly for byte-exact parity against
// splash_store_kv_slot across all formats and edge values.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
inline void splash_test_staged_store_simd(device const SplashLaneRows *layout, device const bfloat *keys,
                                          device const bfloat *values, device const SplashKvPage *page_table,
                                          constant SplashAttentionParams &params, uint3 group, uint simd_lane) {
  const uint head = group.x, row = group.y, s = group.z;
  constant SplashAttentionSequence &sequence = params.sequence[s];
  if (head >= KVHeads || !splash_attention_rows_valid(params, sequence) || row >= sequence.row_bound ||
      row >= splash_attention_rows(layout, params, s).rows)
    return;
  constexpr uint Blocks = HeadDim / 32;
  const ulong staged = ulong(sequence.stage_row) * HeadDim;
  bfloat k[Blocks], v[Blocks];
  splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
    const uint d = g * 32 + simd_lane;
    k[g] = keys[staged + (ulong(head) * sequence.chunk_stride + row) * HeadDim + d];
    v[g] = values[staged + (ulong(head) * HeadDim + d) * sequence.chunk_stride + row];
  });
  splash_store_kv_slot_simd<KVHeads, HeadDim, CacheElement, ValuesTokenMajor>(
      splash_store_page(page_table, sequence, row), sequence, params.kv, head, row, k, v, simd_lane);
}

#define TEST_STAGED_KV_STORE_SIMD(Name, Heads, HeadDim, CacheElement, ValuesTokenMajor)                           \
  kernel void Name(device const SplashLaneRows *layout [[buffer(0)]], device const bfloat *keys [[buffer(1)]],    \
                   device const bfloat *values [[buffer(2)]],                                                     \
                   constant SplashAttentionParams &params [[buffer(3)]],                                          \
                   constant ulong *page_tables [[buffer(4)]],                                                     \
                   uint3 group [[threadgroup_position_in_grid]],                                                  \
                   uint simd_lane [[thread_index_in_simdgroup]]) {                                                \
    splash_test_staged_store_simd<Heads, HeadDim, CacheElement, ValuesTokenMajor>(                                \
        layout, keys, values, splash_attention_page_table(page_tables, params, group.z), params, group,           \
        simd_lane);                                                                                               \
  }
TEST_STAGED_KV_STORE_SIMD(test_staged_kv_store_simd_q8_kv4_d128, 4, 128, int8_t, false)
TEST_STAGED_KV_STORE_SIMD(test_staged_kv_store_simd_bf16_kv4_d128, 4, 128, bfloat, false)
TEST_STAGED_KV_STORE_SIMD(test_staged_kv_store_simd_q8_kv2_d128, 2, 128, int8_t, false)
TEST_STAGED_KV_STORE_SIMD(test_staged_kv_store_simd_bf16_kv2_d128, 2, 128, bfloat, false)
TEST_STAGED_KV_STORE_SIMD(test_staged_kv_store_simd_q4_kv2_d128, 2, 128, SplashKvQ4, false)
TEST_STAGED_KV_STORE_SIMD(test_staged_kv_store_simd_q8_kv2_vt, 2, 256, int8_t, true)
TEST_STAGED_KV_STORE_SIMD(test_staged_kv_store_simd_nvfp4_kv2_vt, 2, 256, SplashKvNvfp4, true)
#undef TEST_STAGED_KV_STORE_SIMD
