#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/rms_inverse.h"

// Inverse RMS from the ascending sum of block simd_sum partials, matching
// rms_inverse_of_sums bit-for-bit with zero threadgroup memory and zero
// barriers.
template <uint HeadDim, class Epsilon = RmsEpsilon>
__attribute__((always_inline)) inline float attention_qkv_rms_inverse(float total) {
#pragma clang fp reassociate(off)
  return rsqrt(total / HeadDim + Epsilon::value);
}

// Each simdgroup (32 lanes) of a threadgroup normalizes one head of one row of
// the packed projection, packing HeadsPerGroup heads per threadgroup with zero
// threadgroup memory, zero barriers, and zero private stack allocas: each query
// head's queries (and, Gated, its output gate after them, or with
// GatesAfterQueries every head's gate after every head's queries), then the K
// heads, whose simdgroups also take the V head of their index; group
// (head_group, row, sequence) takes heads `head_group * HeadsPerGroup +
// simd_group` of row `row` of the dispatch's sequence (SplashAttentionParams),
// read from its packed row (the sequence's layout entry, attention_sequence.h),
// and an excess head or row past the sequence's rows returns. Lane `lane` holds
// the HeadDim / 32 dimensions `g * 32 + lane`. q_norm and k_norm are read in
// their stored type W: bfloat for an MLX target's, float for a GGUF's F32
// norms; their epsilon is Epsilon (rms_inverse.h). Because RotaryPairs is a
// multiple of 32, each rotated pair `(i, i + RotaryPairs)` resides in the same
// lane across register blocks `b` and `b + RotaryPairs / 32` and rotates in
// registers without threadgroup staging. With no pairs (NoPE) the head is kept
// as normalized, and no table is read. A query head is staged at the sequence's
// staging rows for the attention; a K head's key and its V head's value go to
// the row's page slot through the sequence's page table (`page_table`,
// splash_attention_page_table), as the layer's pages store them
// (splash_store_kv_slot_simd), before any tile of the attention reads them.
template <uint QHeads, uint KHeads, uint HeadDim, uint RotaryPairs, bool Gated, class W, typename CacheElement,
          bool ValuesTokenMajor, class Epsilon = RmsEpsilon, bool GatesAfterQueries = false,
          uint HeadsPerGroup = SPLASH_ATTENTION_QKV_HEADS_PER_GROUP>
__attribute__((always_inline)) inline void full_qkv_storage_phase(
    device const bfloat *qkv, device const W *q_norm,
    device const W *k_norm, device const float *rope_cos,
    device const float *rope_sin, device bfloat *queries,
    device const SplashKvPage *page_table, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, uint3 group, uint lane, uint simd_group) {
  static_assert(HeadsPerGroup > 0 && HeadsPerGroup <= 32, "head groups fit in one threadgroup");
  static_assert(QHeads % KHeads == 0);
  static_assert(HeadDim % 32 == 0, "head dimension fills whole simdgroups");
  static_assert(2 * RotaryPairs <= HeadDim, "the rotated pairs are dimensions of the head");
  static_assert(RotaryPairs % 32 == 0, "rotated pairs fill whole simdgroups");
  static_assert(Gated || !GatesAfterQueries, "an ungated projection holds no gates");
  constexpr uint Blocks = HeadDim / 32;
  constexpr uint RotaryBlocks = RotaryPairs / 32;
  // A query head's queries are QStride apart, and the K heads start past every
  // query head's queries and gates (QWidth).
  constexpr uint QStride = Gated && !GatesAfterQueries ? 2 * HeadDim : HeadDim;
  constexpr uint QWidth = (Gated ? 2 : 1) * QHeads * HeadDim, KWidth = KHeads * HeadDim;
  constexpr uint PackedStride = QWidth + 2 * KWidth;
  const uint head = group.x * HeadsPerGroup + simd_group;
  if (head >= QHeads + KHeads)
    return;
  const uint sequence_row = group.y;
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const bool query = head < QHeads;
  // A K head stores its row where its sequence's pages, staging and bound hold
  // it, as the host checks them; its page entry, whose place the parameters
  // give, loads beside the layout's entry and the row's values.
  const bool stores =
      !query && splash_attention_rows_valid(params, sequence) && sequence_row < sequence.row_bound;
  const SplashKvPage page = stores ? splash_store_page(page_table, sequence, sequence_row) : SPLASH_KV_PAGE_ABSENT;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (sequence_row >= rows.rows || (!query && !stores))
    return;
  const uint head_index = query ? head : head - QHeads;
  const ulong packed = ulong(rows.first) + sequence_row;
  device const bfloat *source =
      query ? qkv + packed * PackedStride + head_index * QStride
            : qkv + packed * PackedStride + QWidth + head_index * HeadDim;
  device const W *weight = query ? q_norm : k_norm;

  // Load each 32-dim block in ascending order, accumulating block simd_sums in
  // the exact order of rms_inverse_of_sums, then apply `(element * inverse) * w`
  // so every normalized element matches the per-thread baseline bit-for-bit.
  float elements[Blocks];
  float total = 0.0f;
  splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
#pragma clang fp reassociate(off)
    const float element = float(source[g * 32 + lane]);
    elements[g] = element;
    total += simd_sum(element * element);
  });
  bfloat values[Blocks];
  if (!query) {
    device const bfloat *value_source = source + KWidth;
    splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
      values[g] = value_source[g * 32 + lane];
    });
  }
  float cosine[RotaryBlocks ? RotaryBlocks : 1];
  float sine[RotaryBlocks ? RotaryBlocks : 1];
  if constexpr (RotaryPairs != 0) {
    device const float *cos_row = rope_cos + packed * RotaryPairs;
    device const float *sin_row = rope_sin + packed * RotaryPairs;
    splash_store_unroll<0, RotaryBlocks>([&](uint b) __attribute__((always_inline)) {
      const uint p = b * 32 + lane;
      cosine[b] = cos_row[p];
      sine[b] = sin_row[p];
    });
  } else {
    static_cast<void>(rope_cos);
    static_cast<void>(rope_sin);
    static_cast<void>(cosine);
    static_cast<void>(sine);
  }

  const float inverse = attention_qkv_rms_inverse<HeadDim, Epsilon>(total);
  bfloat normalized[Blocks];
  splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
#pragma clang fp reassociate(off)
    normalized[g] = bfloat((elements[g] * inverse) * float(weight[g * 32 + lane]));
  });

  if constexpr (RotaryPairs != 0) {
    splash_store_unroll<0, RotaryBlocks>([&](uint b) __attribute__((always_inline)) {
#pragma clang fp reassociate(off)
      const float first = float(normalized[b]);
      const float second = float(normalized[b + RotaryBlocks]);
      const float c = cosine[b], s = sine[b];
      normalized[b] = bfloat(first * c - second * s);
      normalized[b + RotaryBlocks] = bfloat(second * c + first * s);
    });
  }

  if (query) {
    const uint kv_head = head_index / (QHeads / KHeads), local_head = head_index % (QHeads / KHeads);
    device bfloat *query_out =
        queries + ((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + sequence_row) *
                       (QHeads / KHeads) +
                   local_head) *
                      HeadDim;
    splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
      query_out[g * 32 + lane] = normalized[g];
    });
    return;
  }
  splash_store_kv_slot_simd<KHeads, HeadDim, CacheElement, ValuesTokenMajor>(
      page, sequence, params.kv, head_index, sequence_row, normalized, values, lane);
}
