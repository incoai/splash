#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_qkv_prepare.h"

// The q/k norms and RoPE of a layer's packed projection rows, which stage
// its queries and store its keys and values in their pages, over the rows of
// a dispatch's sequences (SplashAttentionParams): a threadgroup per (head,
// row, sequence), each sequence's rows from the command's layout (`layout`,
// a SplashLaneRows a sequence).

// W: the q/k norm weights' stored type (float: a GGUF's F32 norms, _f32);
// CacheElement and ValuesTokenMajor: the layer's pages' (int8_t for q8_,
// SplashKvNvfp4 for nvfp4_, SplashKvQ4 for q4_, and
// token-major values for the selected blocks' readers); HeadDim, RotaryPairs
// and Gated: full_qkv_storage_phase's, as are the q/k norms' epsilon, which an
// entry of another than RmsEpsilon (_e5) names after ValuesTokenMajor, the
// first of its last arguments, and GatesAfterQueries after it. A sequence's page table is its entry
// of the command's (splash_attention_page_table), after the parameters.
#define ATTENTION_QKV(Name, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, CacheElement, ...)                  \
  kernel void Name(                                                                                          \
      device const bfloat *qkv [[buffer(0)]],                                                                \
      device const W *q_norm [[buffer(1)]],                                                                  \
      device const W *k_norm [[buffer(2)]],                                                                  \
      device const float *rope_cos [[buffer(3)]],                                                            \
      device const float *rope_sin [[buffer(4)]],                                                            \
      device bfloat *queries [[buffer(5)]],                                                                  \
      device const SplashLaneRows *layout [[buffer(6)]],                                                     \
      constant SplashAttentionParams &params [[buffer(7)]],                                                  \
      constant ulong *page_tables [[buffer(8)]],                                                             \
      uint3 group [[threadgroup_position_in_grid]],                                                          \
      uint thread_index [[thread_index_in_threadgroup]],                                                     \
      uint lane [[thread_index_in_simdgroup]],                                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                  \
    threadgroup float reductions[HeadDim / 32];                                                              \
    threadgroup bfloat normalized[HeadDim];                                                                  \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                              \
    full_qkv_storage_phase<QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, CacheElement, __VA_ARGS__>(       \
        qkv, q_norm, k_norm, rope_cos, rope_sin, queries,                                                    \
        splash_attention_page_table(page_tables, params, group.z), layout, params,                           \
        reductions, normalized, maxima, group, thread_index, lane, simd_group);                              \
  }

// A layer without RoPE (NoPE) binds no tables.
#define ATTENTION_QKV_NOPE(Name, QHeads, KHeads, HeadDim, Gated, W, CacheElement, ...)                         \
  kernel void Name(                                                                                          \
      device const bfloat *qkv [[buffer(0)]],                                                                \
      device const W *q_norm [[buffer(1)]],                                                                  \
      device const W *k_norm [[buffer(2)]],                                                                  \
      device bfloat *queries [[buffer(3)]],                                                                  \
      device const SplashLaneRows *layout [[buffer(4)]],                                                     \
      constant SplashAttentionParams &params [[buffer(5)]],                                                  \
      constant ulong *page_tables [[buffer(6)]],                                                             \
      uint3 group [[threadgroup_position_in_grid]],                                                          \
      uint thread_index [[thread_index_in_threadgroup]],                                                     \
      uint lane [[thread_index_in_simdgroup]],                                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                  \
    threadgroup float reductions[HeadDim / 32];                                                              \
    threadgroup bfloat normalized[HeadDim];                                                                  \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                              \
    full_qkv_storage_phase<QHeads, KHeads, HeadDim, 0, Gated, W, CacheElement, __VA_ARGS__>(                 \
        qkv, q_norm, k_norm, nullptr, nullptr, queries,                                                      \
        splash_attention_page_table(page_tables, params, group.z), layout, params,                           \
        reductions, normalized, maxima, group, thread_index, lane, simd_group);                              \
  }
// Each geometry's instances for its pages' formats and the norm types its
// families load: bf16 (an MLX target's) and F32, or F32 alone for the Qwen4
// families' (_kv2_g12_vt and _kv2_g8_vt, whose pages hold token-major values),
// Flint's (_kv4_g8_d128) and Muse Glimmer's (_kv2_g16_d128, its norms of
// epsilon 1e-5: _e5), whose MLX images widen their norms to the F32 their
// GGUFs hold (model/SafetensorsImage.hpp float32Norms).
#define ATTENTION_QKV_FORMATS(Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, ...)                      \
  ATTENTION_QKV(attention_q8_qkv##Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, int8_t,               \
                __VA_ARGS__)                                                                                 \
  ATTENTION_QKV(attention_bf16_qkv##Suffix, QHeads, KHeads, HeadDim, RotaryPairs, Gated, W, bfloat,             \
                __VA_ARGS__)
ATTENTION_QKV_FORMATS(, 24, 4, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_kv2_g8, 16, 2, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_f32, 24, 4, 256, 32, true, float, false)
ATTENTION_QKV_FORMATS(_kv2_g8_f32, 16, 2, 256, 32, true, float, false)
ATTENTION_QKV_FORMATS(_kv2_g12_vt_f32, 24, 2, 256, 32, true, float, true)
ATTENTION_QKV_FORMATS(_kv2_g8_vt_f32, 16, 2, 256, 32, true, float, true)
// Qwen4-35B-A3B's NVFP4 pages (kv_nvfp4.h), its alone.
ATTENTION_QKV(attention_nvfp4_qkv_kv2_g8_vt_f32, 16, 2, 256, 32, true, float, SplashKvNvfp4, true)
ATTENTION_QKV_FORMATS(_kv2_g16, 32, 2, 256, 32, true, bfloat, false)
ATTENTION_QKV_FORMATS(_kv2_g16_f32, 32, 2, 256, 32, true, float, false)
// Four KV heads of 128 dimensions without an output gate, their whole heads
// rotated (64 pairs) or unrotated.
ATTENTION_QKV_FORMATS(_kv4_g8_d128_f32, 32, 4, 128, 64, false, float, false)
ATTENTION_QKV_NOPE(attention_q8_qkv_kv4_g8_d128_nope_f32, 32, 4, 128, false, float, int8_t, false)
ATTENTION_QKV_NOPE(attention_bf16_qkv_kv4_g8_d128_nope_f32, 32, 4, 128, false, float, bfloat, false)
// Two KV heads of 128 dimensions with an output gate after every query
// head's queries, their whole heads rotated (64 pairs) or unrotated, whose q/k
// norms are of epsilon 1e-5 (Muse Glimmer's).
ATTENTION_QKV_FORMATS(_kv2_g16_d128_e5_f32, 32, 2, 128, 64, true, float, false, RmsEpsilonE5, true)
ATTENTION_QKV_NOPE(attention_q8_qkv_kv2_g16_d128_nope_e5_f32, 32, 2, 128, true, float, int8_t, false,
                   RmsEpsilonE5, true)
ATTENTION_QKV_NOPE(attention_bf16_qkv_kv2_g16_d128_nope_e5_f32, 32, 2, 128, true, float, bfloat, false,
                   RmsEpsilonE5, true)
// Gemma 4 26B-A4B (gemma_qkv_storage_phase), F32 norms, in pages of
// 8 KV heads of 256: its sliding layers' 16 query heads over those 8, the whole
// head rotated (128 pairs); its full layers' 16 over 2 heads of 512 stored as a
// view in them, the first 64 of 256 pairs rotated, K = V (_view).
#define GEMMA_QKV(Name, QHeads, KHeads, HeadDim, RotaryPairs, RotaryHalf, SharedKv, CacheElement)               \
  kernel void Name(                                                                                          \
      device const bfloat *qkv [[buffer(0)]],                                                                \
      device const float *q_norm [[buffer(1)]],                                                              \
      device const float *k_norm [[buffer(2)]],                                                              \
      device const float *rope_cos [[buffer(3)]],                                                            \
      device const float *rope_sin [[buffer(4)]],                                                            \
      device bfloat *queries [[buffer(5)]],                                                                  \
      device const SplashLaneRows *layout [[buffer(6)]],                                                     \
      constant SplashAttentionParams &params [[buffer(7)]],                                                  \
      constant ulong *page_tables [[buffer(8)]],                                                             \
      uint3 group [[threadgroup_position_in_grid]],                                                          \
      uint thread_index [[thread_index_in_threadgroup]],                                                     \
      uint lane [[thread_index_in_simdgroup]],                                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                  \
    threadgroup float reductions[HeadDim / 32];                                                              \
    threadgroup float value_reductions[HeadDim / 32];                                                        \
    threadgroup bfloat normalized[HeadDim];                                                                  \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                              \
    gemma_qkv_storage_phase<QHeads, KHeads, HeadDim, RotaryPairs, RotaryHalf, SharedKv, float, CacheElement, \
                            8, 256>(                                                                         \
        qkv, q_norm, k_norm, rope_cos, rope_sin, queries,                                                    \
        splash_attention_page_table(page_tables, params, group.z), layout, params, reductions,               \
        value_reductions, normalized, maxima, group, thread_index, lane, simd_group);                        \
  }
GEMMA_QKV(attention_q8_qkv_kv8_g2_f32, 16, 8, 256, 128, 128, false, int8_t)
GEMMA_QKV(attention_bf16_qkv_kv8_g2_f32, 16, 8, 256, 128, 128, false, bfloat)
GEMMA_QKV(attention_q8_qkv_kv2_g8_d512_view_f32, 16, 2, 512, 64, 256, true, int8_t)
GEMMA_QKV(attention_bf16_qkv_kv2_g8_d512_view_f32, 16, 2, 512, 64, 256, true, bfloat)
#undef GEMMA_QKV
ATTENTION_QKV_NOPE(attention_q4_qkv_kv2_g16_d128_nope_e5_f32, 32, 2, 128, true, float, SplashKvQ4, false,
                   RmsEpsilonE5, true)
#undef ATTENTION_QKV_FORMATS
#undef ATTENTION_QKV_NOPE
#undef ATTENTION_QKV
