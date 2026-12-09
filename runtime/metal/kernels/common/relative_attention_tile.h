#pragma once

#include "metal/abi/Gguf.h"
#include "metal/abi/RelativeAttention.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/paged_attention_tile.h"
#include "metal/kernels/common/rms_inverse.h"

// Relative attention (ops::RelativeAttention, metal/abi/RelativeAttention.h):
// the paged attention of kernels/common/paged_attention_tile.h, over the same
// pages, tiles, splits and reduce, whose scores also take a bias of each
// key's backward distance mixed by the row's relative states, and whose
// softmax takes a sink of the row's own for each query head. Its page
// softmax, page loop, combine and output row are this file's, each written
// as the shared one is (the same order and names) with these terms added, so
// that the two read side by side; every other helper is the shared one. A
// rotated format (kv_paging.h SplashKvPlanes) is read as the paged attention
// reads it: queries rotated as the store rotates the keys, 4- and 5-bit codes
// expanded to int8 levels in threadgroup memory, and each output row rotated
// back from the values' rotation before it is rounded (kv_rotation.h).

// A projection row of relative attention, a row each of the command's packed
// rows (ops::RelativeAttentionRows): every query head's queries, then their
// output gates, their relative states and their sinks, each a block. The
// projection writing them has whole tiles of GGUF_TILE_COLUMNS outputs
// (ops::Linear), so its rows are Stride apart, the blocks' Width rounded up
// to a tile; the columns past Width are padding, which nothing reads.
template <uint QHeads, uint HeadDim> struct RelativeAttentionRow {
  static constexpr constant uint States = SPLASH_RELATIVE_ATTENTION_STATES;
  static constexpr constant uint GateOffset = QHeads * HeadDim;
  static constexpr constant uint StateOffset = 2 * QHeads * HeadDim;
  static constexpr constant uint SinkOffset = StateOffset + QHeads * States;
  static constexpr constant uint Width = SinkOffset + QHeads;
  static constexpr constant uint Stride = (Width + GGUF_TILE_COLUMNS - 1) / GGUF_TILE_COLUMNS * GGUF_TILE_COLUMNS;
};

// ---- Prepare --------------------------------------------------------------

// The factor that clips a head whose squares sum to `squares` to an L2 norm
// of at most `clip`, in fp32 as the source's: min(1, clip / (|x| + epsilon)).
inline float relative_attention_clip(float squares, float clip) {
  return min(clip / (sqrt(squares) + SPLASH_RELATIVE_ATTENTION_CLIP_EPSILON), 1.0f);
}

// A position-scaled layer's factor of a row at `position`, in fp32 as the
// source's.
inline float relative_attention_log_scale(uint position) {
  return 1.0f + SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA *
                    precise::log(max(float(position + 1) / SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR, 1.0f));
}

// A K head's row and its V head's by one simdgroup (a simdgroup of the
// prepare, or of a decode step's single pass): the key clipped and the value
// normalized, each rounded to bf16, from the row's convolved K and V heads at
// `element` of `keys` and `values`, stored in slot `token` of the page entry
// `page` as splash_store_kv_slot stores them (INT8 codes at the row's largest
// magnitude of each, and their scales; a rotated format's rotated heads as
// its codes, splash_store_rotated). Lane l holds elements l + 32 i of a
// head, whose squares it adds a block of 32 at a time (simd_sum), block after
// block.
template <uint KHeads, uint HeadDim, typename CacheElement>
inline void relative_attention_store_head(device const bfloat *keys, device const bfloat *values, ulong element,
                                          SplashKvPage page, SplashKvLayer kv, uint head, uint token, uint lane) {
#pragma clang fp reassociate(off)
  constexpr uint Blocks = HeadDim / 32;
  float key[Blocks], value[Blocks];
  float key_squares = 0.0f, value_squares = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    key[i] = float(keys[element + 32 * i + lane]);
    value[i] = float(values[element + 32 * i + lane]);
    key_squares += simd_sum(key[i] * key[i]);
    value_squares += simd_sum(value[i] * value[i]);
  }
  const float clip = relative_attention_clip(key_squares, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
  const float inverse = rsqrt(value_squares / HeadDim + kRmsEpsilon);
  bfloat clipped[Blocks], normalized[Blocks];
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    clipped[i] = bfloat(key[i] * clip);
    normalized[i] = bfloat(value[i] * inverse);
  }
  static_assert(splash_kv_element_per_dimension<CacheElement>() || SplashKvPlanes<CacheElement>::Rotated,
                "relative attention stores one element a dimension");
  const SplashKvPageTensors<CacheElement> slab = SplashKvAddressing<KHeads, HeadDim, CacheElement>(kv, head).page(page);
  if constexpr (SplashKvPlanes<CacheElement>::Rotated) {
    using Planes = SplashKvPlanes<CacheElement>;
    // A plane of 4- or 5-bit codes holds two dimensions a byte.
    constexpr uint KeyValues = Planes::KeyBits < 8 ? 2 : 1, ValueValues = Planes::ValueBits < 8 ? 2 : 1;
    float rotated_key[Blocks], rotated_value[Blocks];
#pragma unroll
    for (uint i = 0; i < Blocks; ++i) {
      rotated_key[i] = float(clipped[i]);
      rotated_value[i] = float(normalized[i]);
    }
    splash_kv_simd_rotate<HeadDim, false>(rotated_key, lane);
    splash_kv_simd_rotate<HeadDim, false>(rotated_value, lane);
    float2 maximum = 0.0f;
#pragma unroll
    for (uint i = 0; i < Blocks; ++i)
      maximum = max(maximum, float2(simd_max(abs(rotated_key[i])), simd_max(abs(rotated_value[i]))));
    float key_scale = 0.0f, value_scale = 0.0f;
    float4 fits = 0.0f;
#pragma unroll
    for (uint i = 0; i < Blocks; ++i) {
      const uint dimension = 32 * i + lane;
      float2 key_fit, value_fit;
      key_scale = splash_store_rotated<HeadDim, Planes::KeyBits>(
          slab.keys, splash_kv_key_index<KHeads, HeadDim / KeyValues>(0, 0, token, dimension / KeyValues),
          splash_kv_packed_factor_index<HeadDim, true>(token, dimension), rotated_key[i], maximum.x, dimension,
          key_fit);
      value_scale = splash_store_rotated<HeadDim, Planes::ValueBits>(
          slab.values, splash_kv_value_index<KHeads, HeadDim / ValueValues>(0, 0, token, dimension / ValueValues),
          splash_kv_packed_factor_index<HeadDim, false>(token, dimension), rotated_value[i], maximum.y, dimension,
          value_fit);
      fits += float4(key_fit, value_fit);
    }
    // A 4-bit tensor's refit scale (splash_store_refits, attention_store.h):
    // the row's sums of value x level over level squared.
    if constexpr (splash_store_refits<Planes::KeyBits>() || splash_store_refits<Planes::ValueBits>()) {
      fits = float4(simd_sum(fits.x), simd_sum(fits.y), simd_sum(fits.z), simd_sum(fits.w));
      if constexpr (splash_store_refits<Planes::KeyBits>())
        key_scale = fits.y > 0.0f ? fits.x / fits.y : 0.0f;
      if constexpr (splash_store_refits<Planes::ValueBits>())
        value_scale = fits.w > 0.0f ? fits.z / fits.w : 0.0f;
    }
    if (lane == 0) {
      const ulong scale_index = splash_q8_scale_index<KHeads>(0, 0, token);
      slab.key_scales[scale_index] = key_scale;
      slab.value_scales[scale_index] = value_scale;
    }
  } else if constexpr (!SplashKvFormat<CacheElement>::TokenScales) {
#pragma unroll
    for (uint i = 0; i < Blocks; ++i) {
      slab.keys[splash_kv_key_index<KHeads, HeadDim>(0, 0, token, 32 * i + lane)] = clipped[i];
      slab.values[splash_kv_value_index<KHeads, HeadDim>(0, 0, token, 32 * i + lane)] = normalized[i];
    }
  } else {
    float2 maximum = 0.0f;
#pragma unroll
    for (uint i = 0; i < Blocks; ++i)
      maximum = max(maximum, abs(float2(float(clipped[i]), float(normalized[i]))));
    maximum = float2(simd_max(maximum.x), simd_max(maximum.y));
#pragma unroll
    for (uint i = 0; i < Blocks; ++i) {
      slab.keys[splash_kv_key_index<KHeads, HeadDim>(0, 0, token, 32 * i + lane)] =
          splash_store_code(float(clipped[i]), maximum.x);
      slab.values[splash_kv_value_index<KHeads, HeadDim>(0, 0, token, 32 * i + lane)] =
          splash_store_code(float(normalized[i]), maximum.y);
    }
    if (lane == 0) {
      const ulong scale_index = splash_q8_scale_index<KHeads>(0, 0, token);
      slab.key_scales[scale_index] = maximum.x == 0.0f ? 0.0f : maximum.x / 127.0f;
      slab.value_scales[scale_index] = maximum.y == 0.0f ? 0.0f : maximum.y / 127.0f;
    }
  }
}

// A threadgroup of eight simdgroups per (head, 32 rows, sequence) of a
// dispatch's sequences (SplashAttentionParams): query heads, then K heads,
// whose threadgroups also take the V head of their index. Simdgroup g takes
// rows 4g to 4g + 3 of the 32, a head's row at a time, and stops at its
// sequence's last row. A row's projection row is `projection`
// (RelativeAttentionRow), its convolved K and V rows `keys` and `values`
// (KHeads x HeadDim each), at its packed row.
// A query head's queries are scaled by query_scale ([query head][dimension]),
// clipped and rounded to bf16, as the source's projection returns them, and,
// PositionScaled, scaled again by the row's log scale and rounded; staged as
// the paged attention's ([KV head][row][query head in group][dimension]).
// Its relative states, the first States lanes', are scaled by relative_scale
// ([query head][state]), clipped and scaled alike, and staged as F32 in the
// same order (States a fused row); its sink is staged as F32 (one a fused
// row). A row's position is its sequence's committed tokens plus its row, or
// a tree row's (SplashAttentionParams::trees) its anchor's plus its depth.
// A rotated format's queries are rotated as the store rotates the keys, a
// simdgroup a head (splash_kv_simd_rotate), after they are rounded.
// A K head's key is clipped, its V head's value normalized (times the inverse
// RMS of the head, unweighted), each rounded to bf16, and both stored in the
// row's page slot through its sequence's page table
// (relative_attention_store_head), before any tile reads them. An INT8
// threadgroup whose 32 rows fill one page whole computes them alike but
// stages the page's value codes in `val_tile`, to store each dimension's 32
// as two 16-byte words.
template <uint QHeads, uint KHeads, uint HeadDim, bool PositionScaled, typename CacheElement>
inline void relative_attention_prepare_phase(
    device const bfloat *projection, device const bfloat *keys, device const bfloat *values,
    device const float *query_scale, device const float *relative_scale, device bfloat *queries,
    device float *relative_states, device float *sinks, device const SplashKvPage *page_table,
    device const SplashTreeRow *tree, device const SplashLaneRows *layout, constant SplashAttentionParams &params,
    threadgroup int8_t *val_tile, uint3 group, uint thread_index, uint lane, uint simd_group) {
#pragma clang fp reassociate(off)
  static_assert(QHeads % KHeads == 0);
  using Row = RelativeAttentionRow<QHeads, HeadDim>;
  constexpr uint Group = QHeads / KHeads, States = Row::States;
  constexpr uint RowsPerGroup = SplashKvPageTokens;
  constexpr uint Simdgroups = 8;
  constexpr uint RowsPerSimdgroup = RowsPerGroup / Simdgroups;
  constexpr uint Blocks = HeadDim / 32;
  constexpr uint ValStride = SplashKvPageTokens + 4;
  static_assert(RowsPerGroup % Simdgroups == 0 && HeadDim % 32 == 0,
                "eight simdgroups tile one 32-token KV page across HeadDim");
  static_assert(States <= 32, "one simdgroup clips a head's relative states");
  const uint base_row = group.y * RowsPerGroup;
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (base_row >= rows.rows)
    return;
  if (group.x >= QHeads) {
    if (!splash_attention_rows_valid(params, sequence) || base_row >= sequence.row_bound)
      return;
    const uint active_end = min(rows.rows, sequence.row_bound);
    const uint head = group.x - QHeads;
    const bool full_page = is_same<CacheElement, int8_t>::value &&
                           (sequence.committed_tokens + base_row) % SplashKvPageTokens == 0 &&
                           base_row + RowsPerGroup <= active_end;
    if constexpr (is_same<CacheElement, int8_t>::value) {
      if (full_page) {
        const SplashKvPage page = splash_store_page(page_table, sequence, base_row);
        const SplashKvPageTensors<int8_t> slab =
            SplashKvAddressing<KHeads, HeadDim, int8_t>(params.kv, head).page(page);
        for (uint r = 0; r < RowsPerSimdgroup; ++r) {
          const uint token = simd_group * RowsPerSimdgroup + r;
          const uint sequence_row = base_row + token;
          const ulong element = (ulong(rows.first) + sequence_row) * (KHeads * HeadDim) + head * HeadDim;
          float key[Blocks], value[Blocks];
          float key_squares = 0.0f, value_squares = 0.0f;
#pragma unroll
          for (uint i = 0; i < Blocks; ++i) {
            key[i] = float(keys[element + 32 * i + lane]);
            value[i] = float(values[element + 32 * i + lane]);
            key_squares += simd_sum(key[i] * key[i]);
            value_squares += simd_sum(value[i] * value[i]);
          }
          const float clip = relative_attention_clip(key_squares, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
          const float inverse = rsqrt(value_squares / HeadDim + kRmsEpsilon);
          bfloat clipped[Blocks], normalized[Blocks];
          float2 maximum = 0.0f;
#pragma unroll
          for (uint i = 0; i < Blocks; ++i) {
            clipped[i] = bfloat(key[i] * clip);
            normalized[i] = bfloat(value[i] * inverse);
            maximum = max(maximum, abs(float2(float(clipped[i]), float(normalized[i]))));
          }
          maximum = float2(simd_max(maximum.x), simd_max(maximum.y));
#pragma unroll
          for (uint i = 0; i < Blocks; ++i) {
            const uint dim = 32 * i + lane;
            slab.keys[splash_kv_key_index<KHeads, HeadDim>(0, 0, token, dim)] =
                splash_store_code(float(clipped[i]), maximum.x);
            val_tile[dim * ValStride + token] = splash_store_code(float(normalized[i]), maximum.y);
          }
          if (lane == 0) {
            const ulong scale_index = splash_q8_scale_index<KHeads>(0, 0, token);
            slab.key_scales[scale_index] = maximum.x == 0.0f ? 0.0f : maximum.x / 127.0f;
            slab.value_scales[scale_index] = maximum.y == 0.0f ? 0.0f : maximum.y / 127.0f;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint dim = thread_index >> 1;
        const uint part = thread_index & 1u;
        threadgroup const uint *src =
            reinterpret_cast<threadgroup const uint *>(val_tile + dim * ValStride + part * 16);
        *reinterpret_cast<device uint4 *>(slab.values +
                                          splash_kv_value_index<KHeads, HeadDim, false>(0, 0, part * 16, dim)) =
            uint4(src[0], src[1], src[2], src[3]);
        return;
      }
    }
    for (uint r = 0; r < RowsPerSimdgroup; ++r) {
      const uint sequence_row = base_row + simd_group * RowsPerSimdgroup + r;
      if (sequence_row >= active_end)
        break;
      relative_attention_store_head<KHeads, HeadDim, CacheElement>(
          keys, values, (ulong(rows.first) + sequence_row) * (KHeads * HeadDim) + head * HeadDim,
          splash_store_page(page_table, sequence, sequence_row), params.kv, head,
          (sequence.committed_tokens + sequence_row) % SplashKvPageTokens, lane);
    }
    return;
  }
  const uint head = group.x;
  float qs[Blocks];
#pragma unroll
  for (uint i = 0; i < Blocks; ++i)
    qs[i] = query_scale[head * HeadDim + 32 * i + lane];
  const float rs = lane < States ? relative_scale[head * States + lane] : 0.0f;
  const uint kv_head = head / Group, local_head = head % Group;
  const ulong fused_base = (ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride) * Group + local_head;
  for (uint r = 0; r < RowsPerSimdgroup; ++r) {
    const uint sequence_row = base_row + simd_group * RowsPerSimdgroup + r;
    if (sequence_row >= rows.rows)
      break;
    const ulong packed = ulong(rows.first) + sequence_row;
    float log_scale = 1.0f;
    if constexpr (PositionScaled)
      log_scale = relative_attention_log_scale(sequence.committed_tokens +
                                               (params.trees ? uint(tree[packed].depth) : sequence_row));
    device const bfloat *row = projection + packed * Row::Stride;
    float element[Blocks];
    float squares = 0.0f;
#pragma unroll
    for (uint i = 0; i < Blocks; ++i) {
      element[i] = float(row[head * HeadDim + 32 * i + lane]) * qs[i];
      squares += simd_sum(element[i] * element[i]);
    }
    const float clip = relative_attention_clip(squares, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
    const ulong fused = fused_base + ulong(sequence_row) * Group;
    float rotated[Blocks];
#pragma unroll
    for (uint i = 0; i < Blocks; ++i) {
      bfloat result = bfloat(element[i] * clip);
      if constexpr (PositionScaled)
        result = bfloat(float(result) * log_scale);
      if constexpr (SplashKvPlanes<CacheElement>::Rotated)
        rotated[i] = float(result);
      else
        queries[fused * HeadDim + 32 * i + lane] = result;
    }
    if constexpr (SplashKvPlanes<CacheElement>::Rotated) {
      splash_kv_simd_rotate<HeadDim, false>(rotated, lane);
#pragma unroll
      for (uint i = 0; i < Blocks; ++i)
        queries[fused * HeadDim + 32 * i + lane] = bfloat(rotated[i]);
    }
    const float state = lane < States ? float(row[Row::StateOffset + head * States + lane]) * rs : 0.0f;
    bfloat clipped =
        bfloat(state * relative_attention_clip(simd_sum(state * state), SPLASH_RELATIVE_ATTENTION_STATE_CLIP));
    if constexpr (PositionScaled)
      clipped = bfloat(float(clipped) * log_scale);
    if (lane < States)
      relative_states[fused * States + lane] = float(clipped);
    if (lane == 0)
      sinks[fused] = float(row[Row::SinkOffset + head]);
  }
}

// ---- Page loop ------------------------------------------------------------

// The rows a tile of `fused` fused rows multiplies: a multiple of 8, as MPP's
// matmul2d takes them.
constexpr uint relative_attention_matmul_rows(uint fused) { return (fused + 7) / 8 * 8; }

// A softmax lane's bias: its fused row's relative states, in registers for
// the tile's whole page loop, the layer's table, and the row's position. Each
// of the lane's eight keys at a backward distance d below the extent adds the
// states' dot with table row d: 16 products a key in the lane's registers,
// against a table that stays in cache (64 KiB). A table of each row's 1024
// biases a head, written before the tiles, would cost 96 KiB a row (200 MB a
// 2048-row chunk) and a dispatch more an application. A key past the row
// wraps past the extent: it is masked anyway.
// A tree row's keys of its block sit at the slots of their rows, not of
// their positions: an ancestor at block row j is at depth j's place on the
// row's path, the count of its path's rows before j (metal/abi/VerifyTree.h:
// a path's rows ascend), so its distance is the row's depth less that count.
// `block` is a tree's anchor slot, and past every slot for any other tile.
template <bool PinState> struct RelativeAttentionLane {
  device const float4 *table;
  float4 state[SPLASH_RELATIVE_ATTENTION_STATES / 4];
  uint position;
  uint block;
  uint ancestors;
  uint depth;
};

template <> struct RelativeAttentionLane<false> {
  device const float4 *table;
  device const float4 *state;
  uint position;
  uint block;
  uint ancestors;
  uint depth;
};

template <bool PinState>
inline void relative_attention_add_bias(thread float *score, uint first_key, RelativeAttentionLane<PinState> lane) {
  static_assert(SPLASH_RELATIVE_ATTENTION_STATES == 16, "four float4 states a row");
  const float4 s0 = lane.state[0], s1 = lane.state[1], s2 = lane.state[2], s3 = lane.state[3];
#pragma unroll
  for (uint j = 0; j < 8; ++j) {
    const uint key = first_key + j;
    const uint distance =
        key >= lane.block ? lane.depth - popcount(lane.ancestors & ((1u << min(key - lane.block, 31u)) - 1u))
                          : lane.position - key;
    if (distance < SPLASH_RELATIVE_ATTENTION_EXTENT) {
      device const float4 *bias = lane.table + ulong(distance) * 4;
      score[j] += dot(s0, bias[0]) + dot(s1, bias[1]) + dot(s2, bias[2]) + dot(s3, bias[3]);
    }
  }
}

template <bool PinState>
inline void relative_attention_add_bias_staged(thread float *score, uint first_key,
                                               RelativeAttentionLane<PinState> lane,
                                               threadgroup const float4 *bias_tile, uint bias_min, uint bias_span) {
  static_assert(SPLASH_RELATIVE_ATTENTION_STATES == 16, "four float4 states a row");
  const float4 s0 = lane.state[0], s1 = lane.state[1], s2 = lane.state[2], s3 = lane.state[3];
#pragma unroll
  for (uint j = 0; j < 8; ++j) {
    const uint offset = lane.position - (first_key + j) - bias_min;
    if (offset < bias_span) {
      threadgroup const float4 *bias = bias_tile + offset * 4;
      score[j] += dot(s0, bias[0]) + dot(s1, bias[1]) + dot(s2, bias[2]) + dot(s3, bias[3]);
    }
  }
}

// splash_attention_page_softmax with the bias: Biased, a page that holds a
// key within the extent of some row of the tile, adds the lane's to its
// scaled scores (after an INT8 page's key scales and the query codes' scale);
// a page below every row's extent takes none.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint Window, bool Quantized, bool Masked, bool Biased,
          bool PinState, bool StageBias, typename Score>
inline void relative_attention_page_softmax(
    threadgroup const Score *scores, float score_scale, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    device const float4 *key_scales, device const float4 *value_scales,
    uint token_start,
    uint visible_tokens, uint committed_tokens, uint active_rows,
    bool tree, uint anchor, uint ancestors, uint depth,
    RelativeAttentionLane<PinState> relative, uint bias_min, uint bias_span, uint thread_index) {
  constexpr uint N = SplashKvPageTokens;
  constexpr uint FusedRows = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = SplashAttentionLanesPerRow;
  static_assert(N == LanesPerRow * TokensPerLane, "four lanes of eight tokens span one page");
  static_assert(LanesPerRow * FusedRows <= 256,
                "one softmax lane per thread of the 256-thread tile");
  const bool active_lane = thread_index < LanesPerRow * FusedRows;
  if constexpr (!(StageBias && Biased)) {
    if (!active_lane)
      return;
  }
  uint fused_row = 0, column = 0;
  float4 low(0.0f), high(0.0f);
  if (!(StageBias && Biased) || active_lane) {
    fused_row = thread_index / LanesPerRow;
    column = thread_index % LanesPerRow * TokensPerLane;
    bool seen[TokensPerLane];
    if constexpr (Masked) {
      const uint query_row = fused_row / QueryHeadsPerKVHead;
      const uint causal_end =
          committed_tokens + min(query_row, active_rows - 1) + 1;
      const uint start = splash_attention_window_start<Window>(tree ? anchor + depth : causal_end - 1);
      const uint limit = min(visible_tokens, causal_end) - start;
      const uint token = token_start + column - start;
      uint off_path = 0;
      if (tree && token_start + N > anchor) {
#pragma unroll
        for (uint j = 0; j < TokensPerLane; ++j) {
          const uint slot = token_start + column + j;
          off_path |= uint(slot >= anchor && !((ancestors >> min(slot - anchor, 31u)) & 1u)) << j;
        }
      }
#pragma unroll
      for (uint j = 0; j < TokensPerLane; ++j)
        seen[j] = token + j < limit && !((off_path >> j) & 1u);
    } else {
#pragma unroll
      for (uint j = 0; j < TokensPerLane; ++j)
        seen[j] = true;
    }
    threadgroup const vec<Score, 4> *scores4 =
        reinterpret_cast<threadgroup const vec<Score, 4> *>(scores + fused_row * N + column);
    const uint vector = column / 4;
    float score[TokensPerLane];
    {
      float4 s_low = float4(scores4[0]), s_high = float4(scores4[1]);
      if constexpr (Quantized) {
        s_low *= key_scales[vector];
        s_high *= key_scales[vector + 1];
      }
      s_low *= score_scale;
      s_high *= score_scale;
      score[0] = s_low.x, score[1] = s_low.y, score[2] = s_low.z, score[3] = s_low.w;
      score[4] = s_high.x, score[5] = s_high.y, score[6] = s_high.z, score[7] = s_high.w;
    }
    if constexpr (Biased) {
      if constexpr (StageBias) {
        if (bias_span != 0)
          relative_attention_add_bias_staged(score, token_start + column, relative,
                                             reinterpret_cast<threadgroup const float4 *>(probabilities), bias_min,
                                             bias_span);
        else
          relative_attention_add_bias(score, token_start + column, relative);
      } else {
        relative_attention_add_bias(score, token_start + column, relative);
      }
    }
    float local_max = -INFINITY;
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j) {
      score[j] = seen[j] ? score[j] : -INFINITY;
      local_max = max(local_max, score[j]);
    }
    local_max = max(local_max, simd_shuffle_xor(local_max, 1));
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
    const float previous_max = row_max[fused_row];
    const float next_max = max(previous_max, local_max);
    float probability[TokensPerLane];
    float local_sum = 0.0f;
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j) {
      probability[j] = seen[j] ? fast::exp(score[j] - next_max) : 0.0f;
      local_sum += probability[j];
    }
    local_sum += simd_shuffle_xor(local_sum, 1);
    local_sum += simd_shuffle_xor(local_sum, 2);
    if (column == 0) {
      const float scale = next_max == -INFINITY || next_max == previous_max
                              ? 1.0f
                              : fast::exp(previous_max - next_max);
      previous_scale[fused_row] = scale;
      row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
      row_max[fused_row] = next_max;
      if (scale != 1.0f)
        atomic_store_explicit(rescale, 1u, memory_order_relaxed);
    }
    float4 low_scales(1.0f), high_scales(1.0f);
    if constexpr (Quantized) {
      low_scales = value_scales[vector];
      high_scales = value_scales[vector + 1];
    }
    low = float4(seen[0] ? probability[0] * low_scales.x : 0.0f,
                 seen[1] ? probability[1] * low_scales.y : 0.0f,
                 seen[2] ? probability[2] * low_scales.z : 0.0f,
                 seen[3] ? probability[3] * low_scales.w : 0.0f);
    high = float4(seen[4] ? probability[4] * high_scales.x : 0.0f,
                  seen[5] ? probability[5] * high_scales.y : 0.0f,
                  seen[6] ? probability[6] * high_scales.z : 0.0f,
                  seen[7] ? probability[7] * high_scales.w : 0.0f);
  }
  if constexpr (StageBias && Biased)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!(StageBias && Biased) || active_lane) {
    threadgroup bfloat4 *probabilities4 = reinterpret_cast<threadgroup bfloat4 *>(
        probabilities + fused_row * N + column);
    probabilities4[0] = bfloat4(low);
    probabilities4[1] = bfloat4(high);
  }
}

// The page-softmax call of one page: Masked unless every row of the tile
// sees it wholly, Biased from the tile's first biased page on.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint Window, bool Quantized, bool Biased, bool PinState,
          bool StageBias, typename Score>
inline void relative_attention_page(
    bool masked, threadgroup const Score *scores, float score_scale, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum, threadgroup float *previous_scale,
    threadgroup atomic_uint *rescale, device const float *key_scales, device const float *value_scales,
    uint token_start, uint visible_tokens, uint committed_tokens, uint active_rows, bool tree, uint anchor,
    uint ancestors, uint depth, RelativeAttentionLane<PinState> relative, uint bias_min, uint bias_span,
    uint thread_index) {
  if (masked)
    relative_attention_page_softmax<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, true, Biased, PinState,
                                    StageBias>(
        scores, score_scale, probabilities, row_max, row_sum, previous_scale, rescale,
        reinterpret_cast<device const float4 *>(key_scales), reinterpret_cast<device const float4 *>(value_scales),
        token_start, visible_tokens, committed_tokens, active_rows, tree, anchor, ancestors, depth, relative,
        bias_min, bias_span, thread_index);
  else
    relative_attention_page_softmax<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, false, Biased, PinState,
                                    StageBias>(
        scores, score_scale, probabilities, row_max, row_sum, previous_scale, rescale,
        reinterpret_cast<device const float4 *>(key_scales), reinterpret_cast<device const float4 *>(value_scales),
        token_start, visible_tokens, committed_tokens, active_rows, tree, anchor, ancestors, depth, relative,
        bias_min, bias_span, thread_index);
}

// The pages a tile's history split `split` of `splits` reads, as the split,
// the reduce and the single pass derive them: the balanced partition of the
// pages from its window's first (splash_attention_first_page, from its first
// row's position or a tree's anchor's) to its last row's, the split's run
// [begin, end), empty past the pages, and the runs that hold pages
// (`written`), whose partials a combine reads.
struct RelativeAttentionPages {
  uint begin;
  uint end;
  uint written;
};

template <uint Window>
inline RelativeAttentionPages relative_attention_pages(uint first_position, uint active_rows, bool tree, uint anchor,
                                                       uint splits, uint split) {
  const uint pages = splash_attention_pages(first_position + active_rows);
  uint first_page = 0;
  if constexpr (Window != 0)
    first_page = splash_attention_first_page<Window>(splash_attention_window_position(tree, anchor, first_position));
  const uint per_split = splash_attention_pages_per_split(pages - first_page, splits);
  const uint begin = first_page + split * per_split;
  return {begin, min(pages, begin + per_split), (pages - first_page + per_split - 1) / per_split};
}

// splash_paged_attention_tile with the bias, over a split's nonempty run of
// pages (relative_attention_pages): the tile's fused rows' relative states
// (`states`, staged as their queries) and the layer's bias table (`table`).
// Its softmax lanes load their rows' states and positions once; the pages
// from the first that holds a key within the extent of the tile's first row's
// position (a tree's anchor's, as its window's) take the bias, the pages
// below it, past every row's extent, none. Int8Queries writes the tile's
// query codes to `query_codes` (M x HeadDim bytes the threadgroup owns).
// BoundedRescale bounds the running output's rescale by the tile's fused
// rows, the form the GPU family takes for the tile's shape (below). Then
// `store` stores the running output of the tile's fused rows (an
// M x HeadDim cooperative tensor, its argument, every element of which
// running_full says is valid) and their statistics, which row_max and row_sum
// hold. A plane of 4- or 5-bit codes is read from `key_tile` or `value_tile`
// (N x HeadDim int8 levels each, SPLASH_KV_TILES), expanded without a barrier
// of its own: the first page's keys before the loop, and a page's values and
// the next page's keys beside its softmax, after the barrier that ends the
// page's QK and the PV before it, which read them last.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim,
          uint Window, typename CacheElement, bool Int8Queries, bool BoundedRescale, class Store, class... KvTiles>
inline void relative_attention_page_loop(
    device bfloat *tile_queries, device int8_t *query_codes, device const float *states,
    device const float *table, device const SplashKvPage *page_table,
    SplashKvLayer kv, uint kv_head, uint committed_tokens, uint active_rows, RelativeAttentionPages run,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    SplashAttentionTree tree, uint thread_index, Store store, KvTiles... tiles) {
  constexpr ushort M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr ushort MM = relative_attention_matmul_rows(M);
  using Planes = SplashKvPlanes<CacheElement>;
  static_assert(splash_kv_element_per_dimension<CacheElement>() || Planes::Rotated,
                "the page loop reads one element a dimension");
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  constexpr bool PackedKeys = splash_kv_grouped<CacheElement, false>();
  constexpr bool PackedValues = splash_kv_grouped<CacheElement, true>();
  using KeyPointer = conditional_t<PackedKeys, threadgroup int8_t *, device typename Planes::Key *>;
  using ValuePointer = conditional_t<PackedValues, threadgroup int8_t *, device typename Planes::Value *>;
  constexpr ushort N = SplashKvPageTokens;
  constexpr ushort D = HeadDim;
  constexpr uint States = SPLASH_RELATIVE_ATTENTION_STATES;
  const uint fused_rows = active_rows * QueryHeadsPerKVHead;
  const bool in_tree = tree.rows != nullptr;
  const uint visible_tokens = committed_tokens + active_rows;
  static_assert(is_same<CacheElement, int8_t>::value || !Int8Queries, "INT8 queries take INT8 keys");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  device QueryElement *queries;
  float score_scale = splash_attention_scale<HeadDim>();
  if constexpr (Int8Queries) {
    queries = query_codes;
    if (thread_index / SplashAttentionLanesPerRow < fused_rows)
      score_scale *= splash_attention_query_codes<M, HeadDim>(tile_queries, queries, thread_index);
  } else {
    queries = tile_queries;
  }
  if (thread_index < M) {
    row_max[thread_index] = -INFINITY;
    row_sum[thread_index] = 0.0f;
  } else if (thread_index < MM) {
    // A pad row, which no softmax lane owns, keeps its running output's scale.
    previous_scale[thread_index] = 1.0f;
  }
  uint ancestors = 0, depth = 0;
  if (in_tree && thread_index < SplashAttentionLanesPerRow * M) {
    const SplashTreeRow place =
        tree.rows[min(thread_index / SplashAttentionLanesPerRow / QueryHeadsPerKVHead, active_rows - 1)];
    ancestors = place.ancestors;
    depth = place.depth;
  }
  // The lane's fused row's states and position, a row past the tile's active
  // rows its last's, as its depth. Wide tiles (RowsPerTile > 8, TG-memory
  // capped at 2 TGs/core) pin the 16 state floats in registers; narrow decode
  // tiles keep a pointer so freeing 14 live registers unlocks higher occupancy.
  constexpr bool PinState = RowsPerTile > 8;
  RelativeAttentionLane<PinState> lane{};
  if (thread_index < SplashAttentionLanesPerRow * M) {
    const uint fused_row = thread_index / SplashAttentionLanesPerRow;
    const uint row = min(fused_row / QueryHeadsPerKVHead, active_rows - 1);
    device const float4 *row_states = reinterpret_cast<device const float4 *>(
        states + (row * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead) * States);
    if constexpr (PinState) {
#pragma unroll
      for (uint i = 0; i < States / 4; ++i)
        lane.state[i] = row_states[i];
    } else {
      lane.state = row_states;
    }
    lane.table = reinterpret_cast<device const float4 *>(table);
    lane.position = in_tree ? tree.anchor + depth : committed_tokens + row;
    lane.block = in_tree ? tree.anchor : 0xffffffffu;
    lane.ancestors = ancestors;
    lane.depth = depth;
  }
  // The first page that holds a key within the extent of the tile's first
  // row: keys from its position less Extent - 1 on.
  const uint biased_page = splash_attention_first_page<SPLASH_RELATIVE_ATTENTION_EXTENT - 1>(
      splash_attention_window_position(in_tree, tree.anchor, committed_tokens));
  if constexpr (PackedKeys)
    splash_kv_packed_expand_keys<HeadDim, Planes::KeyBits>(
        SplashKvAddressing<KVHeads, HeadDim, CacheElement>(kv, kv_head).page(page_table[run.begin]).keys, splash_kv_tile<0>(tiles...),
        thread_index);
  threadgroup_barrier(Int8Queries ? mem_flags::mem_threadgroup | mem_flags::mem_device
                                  : mem_flags::mem_threadgroup);

  threadgroup Score *page_score_tile = reinterpret_cast<threadgroup Score *>(scores);
  // The queries' tensor spans the MM rows its static slice multiplies, past
  // the active ones (their rows of the staging or of the codes' slot, which
  // no active row's scores read): a static slice is not checked against its
  // tensor's extents, and one past them is an invalid tensor argument, whose
  // reads macOS 27's shader validation returns as zeros.
  auto qt = tensor(queries, dextents<int, 2>{D, MM}, array<int, 2>{1, D});
  auto st = tensor(page_score_tile, dextents<int, 2>{N, MM}, array<int, 2>{1, N});
  auto pt = tensor(probabilities, dextents<int, 2>{N, MM}, array<int, 2>{1, N});
  auto p0 = pt.slice<N, MM>(0, 0);
  auto key_type = tensor(static_cast<KeyPointer>(nullptr), dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto value_type = tensor(static_cast<ValuePointer>(nullptr), dextents<int, 2>{N, D}, array<int, 2>{1, N});
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, kv_head);
  auto q0 = qt.template slice<D, MM>(0, 0);
  auto k0 = key_type.template slice<D, N>(0, 0);
  auto v0 = value_type.template slice<N, D>(0, 0);
  constexpr auto qk_descriptor =
      matmul2d_descriptor(MM, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(MM, D, N, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(v0), float>();
  const bool running_full =
      uint(running.get_capacity()) * (8u * 32u) == uint(MM) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  const SplashAttentionWholePages whole =
      splash_attention_whole_pages<Window>(committed_tokens, active_rows, in_tree, tree.anchor);
  for (uint page = run.begin; page < run.end; ++page) {
    threadgroup atomic_uint *page_rescale = rescale + (page & 1u);
    const SplashKvPageTensors<CacheElement> tensors =
        addressing.page(page_table[page]);
    uint token_start = page * N;
    auto kt = tensor(splash_kv_read_plane<PackedKeys, 0>(tensors.keys, tiles...), dextents<int, 2>{D, N},
                     array<int, 2>{1, D});
    auto vt = tensor(splash_kv_read_plane<PackedValues, 1>(tensors.values, tiles...), dextents<int, 2>{N, D},
                     array<int, 2>{1, N});

    auto page_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(k0), Score>();
    auto ks = kt.template slice<D, N>(0, 0);
    qk.run(q0, ks, page_scores);
    page_scores.store(st.template slice<N, MM>(0, 0));
    constexpr bool AlwaysBiased = Window != 0 && Window < SPLASH_RELATIVE_ATTENTION_EXTENT;
    constexpr bool StageBias =
        (RowsPerTile >= 16) &&
        ((RowsPerTile + N - 1) * States * sizeof(float) <= MM * N * sizeof(bfloat));
    uint bias_min = 0, bias_span = 0;
    if constexpr (StageBias) {
      if (!in_tree && (AlwaysBiased || page >= biased_page)) {
        // Ensure prior page's pv.run finished reading probabilities before
        // staging this page's bias slice into it (qk.run + scores store already
        // overlapped with prior pv.run).
        if (page > run.begin)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint max_pos = committed_tokens + active_rows - 1;
        if (max_pos >= token_start) {
          bias_min = committed_tokens > token_start + (N - 1) ? committed_tokens - (token_start + (N - 1)) : 0u;
          const uint bias_max = min(max_pos - token_start, uint(SPLASH_RELATIVE_ATTENTION_EXTENT - 1));
          if (bias_min <= bias_max) {
            bias_span = bias_max - bias_min + 1;
            threadgroup float4 *bias_tile = reinterpret_cast<threadgroup float4 *>(probabilities);
            device const float4 *table4 = reinterpret_cast<device const float4 *>(table) + ulong(bias_min) * 4;
            if (thread_index < bias_span * 4)
              bias_tile[thread_index] = table4[thread_index];
          }
        }
      }
    }
    if (thread_index == 0)
      atomic_store_explicit(page_rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool masked = !(page >= whole.begin && page < whole.end);
    if constexpr (AlwaysBiased) {
      relative_attention_page<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, true, PinState, StageBias>(
          masked, page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale, page_rescale,
          tensors.key_scales, tensors.value_scales, token_start, visible_tokens, committed_tokens, active_rows,
          in_tree, tree.anchor, ancestors, depth, lane, bias_min, bias_span, thread_index);
    } else if (page >= biased_page) {
      relative_attention_page<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, true, PinState, StageBias>(
          masked, page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale, page_rescale,
          tensors.key_scales, tensors.value_scales, token_start, visible_tokens, committed_tokens, active_rows,
          in_tree, tree.anchor, ancestors, depth, lane, bias_min, bias_span, thread_index);
    } else {
      relative_attention_page<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, false, PinState, StageBias>(
          masked, page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale, page_rescale,
          tensors.key_scales, tensors.value_scales, token_start, visible_tokens, committed_tokens, active_rows,
          in_tree, tree.anchor, ancestors, depth, lane, 0, 0, thread_index);
    }
    // The page's QK and the PV before it are done with the tiles.
    if constexpr (PackedValues)
      splash_kv_packed_expand_values<HeadDim>(tensors.values, splash_kv_tile<1>(tiles...), thread_index);
    if constexpr (PackedKeys) {
      if (page + 1 < run.end)
        splash_kv_packed_expand_keys<HeadDim, Planes::KeyBits>(addressing.page(page_table[page + 1]).keys, splash_kv_tile<0>(tiles...),
                                                               thread_index);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The running output's rescale, every element by its row's scale. The
    // compiler schedules this loop by its form, and which form runs faster
    // depends on the tile's rows and the GPU family, so the host chooses it
    // for each tile shape (BoundedRescale; ops::AttentionCalibration::
    // boundedRescaleRows): the rows' bound, which every element of a tile of
    // whole matmul rows meets, or none (a pad row's scale is 1). Unrolled in
    // full the bounded loop took the split's tiles of 24 rows 8-14% less time
    // again (20-core M5 Pro; 2-12% on a 10-core M4).
    if (atomic_load_explicit(page_rescale, memory_order_relaxed)) {
#pragma clang loop unroll(full)
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index))
          continue;
        auto coordinates = running.get_multidimensional_index(index);
        if (!BoundedRescale || coordinates[1] < M)
          running[index] *= previous_scale[coordinates[1]];
      }
    }
    auto vs = vt.template slice<N, D>(0, 0);
    pv.run(p0, vs, running);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  store(running, running_full);
}

// ---- Reduce ---------------------------------------------------------------

// A fused row's combine of its splits and its sink, which the reduce
// (relative_attention_combine_splits, relative_attention_output_row), a
// decode step's single pass (relative_attention_combine_weights, _row,
// relative_attention_output_quad) and the direct kernels, of one split
// (relative_attention_direct_phase), each compute in the same order and
// rounding: each split's weight, from its maximum and the row's over its
// splits' and its sink (relative_attention_split_weight); the denominator,
// the splits' weighted sums in their order and then the sink's term
// (relative_attention_denominator); each element's quotient of its splits'
// weighted outputs and the denominator, 0 without one, rounded to bf16; and
// its gated output (relative_attention_gated). The weight and the
// denominator are computed uncontracted (contract(off)): a row of one split
// rounds its split's product before it adds the sink's term, as the loop
// over splits does, where one fused multiply-add of the two gave other bits.
// Each is always inlined, so that its callers compile as they did with its
// expression in place.

// The weight of a split of maximum `maximum` in a row of maximum
// `row_maximum`.
__attribute__((always_inline)) inline float relative_attention_split_weight(float maximum, float row_maximum) {
#pragma clang fp contract(off)
  return fast::exp(maximum - row_maximum);
}

// A row's denominator: its splits' weighted sums, `splits`, then its sink's
// term.
__attribute__((always_inline)) inline float relative_attention_denominator(float splits, float sink,
                                                                           float row_maximum) {
#pragma clang fp contract(off)
  return splits + fast::exp(sink - row_maximum);
}

// An element's gated output: its value as the combine rounds it, `value`,
// times the sigmoid of its query head's `gate`, rounded to bf16.
__attribute__((always_inline)) inline bfloat relative_attention_gated(float value, float gate) {
  return bfloat(value * splash_sigmoid(gate));
}

// splash_attention_combine_splits with the row's own sink, `sink` (the
// scores' scale is not applied to it): one more key with no value, in the
// maximum and, after the splits in their order, the denominator; rounded to
// Out (bf16; a rotated format's reduce takes fp32, which it rounds once it
// has turned it back).
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim, typename Out = bfloat>
inline Out relative_attention_combine_splits(
    device const float *partials, device const float *statistics, uint active_rows, uint written,
    ulong head_slot, uint fused_row, uint thread_index,
    threadgroup float *weights, threadgroup float *group_values, float sink) {
  constexpr uint M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint D = HeadDim;
  static_assert(D >= SPLASH_ATTENTION_MAXIMUM_SPLITS, "a thread per split");
  if (fused_row / QueryHeadsPerKVHead >= active_rows)
    return Out(0.0f);
  const uint lane = thread_index % 32, sg = thread_index / 32;
  const ulong stat = ((head_slot + thread_index) * M + fused_row) * 2;
  const float maximum = thread_index < written ? statistics[stat] : -INFINITY;
  const float group_maximum = simd_max(maximum);
  if (lane == 0) group_values[sg] = group_maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float split_maximum = simd_max(lane < D / 32 ? group_values[lane] : -INFINITY);
  const float row_maximum = max(split_maximum, sink);
  if (thread_index < written)
    weights[thread_index] = relative_attention_split_weight(maximum, row_maximum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float numerator = 0.0f, denominator = 0.0f;
  // Both accumulations in the original split order, as the shared combine's.
  for (uint split = 0; split < written; ++split) {
    const float weight = weights[split];
    const ulong stat = ((head_slot + split) * M + fused_row) * 2;
    numerator += weight *
        partials[((head_slot + split) * M + fused_row) * D + thread_index];
    denominator += weight * statistics[stat + 1];
  }
  denominator = relative_attention_denominator(denominator, sink, row_maximum);
  return Out(denominator > 0.0f ? numerator / denominator : 0.0f);
}

// The attention's output of one fused row, as splash_attention_output_row
// (attention_gate.h) writes a gated one: `value` times the sigmoid of its
// query head's gate in its projection row (RelativeAttentionRow's gate
// block), at row `output` of `hidden` and, with Table, of the
// out-projection's Table16 input and its sums.
template <uint QHeads, uint HeadDim, bool Table>
inline void relative_attention_output_row(bfloat value, device const bfloat *projection, device bfloat *hidden,
                                          device bfloat *table, device float *sums, ulong packed, ulong output,
                                          uint query_head, uint dimension, bool writes, threadgroup bfloat *pairs) {
  using Row = RelativeAttentionRow<QHeads, HeadDim>;
  constexpr uint Width = QHeads * HeadDim;
  static_assert(HeadDim % 64 == 0, "a head's elements fill whole simdgroups of pairs");
  bfloat element = value;
  if (writes) {
    const float gate = float(projection[packed * Row::Stride + Row::GateOffset + query_head * HeadDim + dimension]);
    element = relative_attention_gated(float(value), gate);
    hidden[output * Width + query_head * HeadDim + dimension] = element;
  }
  if constexpr (Table) {
    pairs[dimension] = element;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (writes && dimension < HeadDim / 2) {
      const uint first = query_head * HeadDim + 2 * dimension;
      gguf_sg::Table16::write(table + output / 8 * Width * 8,
                              sums + output / 8 * gguf_sg::Table16::sums_per_tile(Width), Width, first / 64,
                              output % 8, dimension % 32, pairs[2 * dimension], pairs[2 * dimension + 1]);
    }
  }
}

// ---- Single pass ----------------------------------------------------------

// A decode step's attention of a layer in one dispatch (ops::RelativeAttention
// ::addDecode, relative_attention_decode_phase): each threadgroup of a lane's
// tile prepares what its split reads itself, then runs the split's page loop,
// and the split that finishes last combines the tile's splits as the reduce
// does. These compute every value as the prepare and the reduce do, in the same
// order: a simdgroup a head, as the prepare's simdgroups (whose
// relative_attention_store_head it shares), where the reduce spreads a head
// over a threadgroup.

// A query head's row by one simdgroup, as a simdgroup of the prepare
// (relative_attention_prepare_phase) prepares it: its queries, scaled,
// clipped and rounded, and, PositionScaled, scaled by the log scale of the
// row's `position` and rounded again, to `queries` (HeadDim bf16), and its
// relative states to `states` (F32, the first States lanes'), from the row's
// projection row `row` (RelativeAttentionRow); Rotated, the queries rotated
// as the prepare's (splash_kv_simd_rotate).
template <uint QHeads, uint HeadDim, bool PositionScaled, bool Rotated = false>
inline void relative_attention_stage_head(device const bfloat *row, device const float *query_scale,
                                          device const float *relative_scale, uint head, uint position,
                                          device bfloat *queries, device float *states, uint lane) {
#pragma clang fp reassociate(off)
  using Row = RelativeAttentionRow<QHeads, HeadDim>;
  constexpr uint Blocks = HeadDim / 32, States = Row::States;
  float element[Blocks];
  float squares = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    const uint dimension = head * HeadDim + 32 * i + lane;
    element[i] = float(row[dimension]) * query_scale[dimension];
    squares += simd_sum(element[i] * element[i]);
  }
  const float clip = relative_attention_clip(squares, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
  float log_scale = 1.0f;
  if constexpr (PositionScaled)
    log_scale = relative_attention_log_scale(position);
  float rotated[Blocks];
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    bfloat result = bfloat(element[i] * clip);
    if constexpr (PositionScaled)
      result = bfloat(float(result) * log_scale);
    if constexpr (Rotated)
      rotated[i] = float(result);
    else
      queries[32 * i + lane] = result;
  }
  if constexpr (Rotated) {
    splash_kv_simd_rotate<HeadDim, false>(rotated, lane);
#pragma unroll
    for (uint i = 0; i < Blocks; ++i)
      queries[32 * i + lane] = bfloat(rotated[i]);
  }
  const float state =
      lane < States ? float(row[Row::StateOffset + head * States + lane]) * relative_scale[head * States + lane]
                    : 0.0f;
  bfloat clipped =
      bfloat(state * relative_attention_clip(simd_sum(state * state), SPLASH_RELATIVE_ATTENTION_STATE_CLIP));
  if constexpr (PositionScaled)
    clipped = bfloat(float(clipped) * log_scale);
  if (lane < States)
    states[lane] = float(clipped);
}

// relative_attention_combine_splits of a tile's fused rows by the split that
// arrives last, in two phases over the published splits' partials and
// statistics (split_reduce.h), read coherently. First a thread a fused row:
// its maximum over its splits' and its sink, each split's weight into
// `weights` ([fused row][split]) and its denominator, the splits' in their
// order and then the sink's, into `denominators`. Then, past a barrier, a
// simdgroup a fused row, a lane each four of its dimensions: their
// numerators, the splits' in their order, whose loads a lane issues
// CombineSplits splits at a time before it adds them, and their quotients,
// as the reduce's. A simdgroup that combined two dimensions of a row at a
// time, its lanes holding the splits' weights, had waited on each split's
// load of each of its six rows of an 8-row tile in turn: a verify step's
// layer took 10% longer (8 rows) and 12% (16), a 1-row step's 6% less
// (20-core M5 Pro).
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim>
inline void relative_attention_combine_weights(device coherent(device) const float *statistics, uint written,
                                               ulong head_slot, uint fused_row, float sink, threadgroup float *weights,
                                               threadgroup float *denominators) {
  constexpr uint M = RowsPerTile * QueryHeadsPerKVHead;
  float maximum = sink;
  for (uint split = 0; split < written; ++split)
    maximum = max(maximum, statistics[((head_slot + split) * M + fused_row) * 2]);
  float denominator = 0.0f;
  for (uint split = 0; split < written; ++split) {
    const ulong stat = ((head_slot + split) * M + fused_row) * 2;
    const float weight = relative_attention_split_weight(statistics[stat], maximum);
    weights[fused_row * written + split] = weight;
    denominator += weight * statistics[stat + 1];
  }
  denominators[fused_row] = relative_attention_denominator(denominator, sink, maximum);
}

template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim>
inline float4 relative_attention_combine_row(device coherent(device) const float *partials, uint written,
                                             ulong head_slot, uint fused_row, uint dimension,
                                             threadgroup const float *weights, float denominator) {
  constexpr uint M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint D = HeadDim;
  constexpr uint CombineSplits = 4;
  float4 numerator = 0.0f;
  for (uint first = 0; first < written; first += CombineSplits) {
    float4 partial[CombineSplits];
#pragma unroll
    for (uint i = 0; i < CombineSplits; ++i)
      partial[i] = first + i < written ? *reinterpret_cast<device coherent(device) const float4 *>(
                                             partials + ((head_slot + first + i) * M + fused_row) * D + dimension)
                                       : float4(0.0f);
#pragma unroll
    for (uint i = 0; i < CombineSplits && first + i < written; ++i) {
      const float weight = weights[fused_row * written + first + i];
      numerator.x += weight * partial[i].x;
      numerator.y += weight * partial[i].y;
      numerator.z += weight * partial[i].z;
      numerator.w += weight * partial[i].w;
    }
  }
  return denominator > 0.0f ? float4(numerator.x / denominator, numerator.y / denominator,
                                     numerator.z / denominator, numerator.w / denominator)
                            : float4(0.0f);
}

// relative_attention_output_row of a fused row's four dimensions from
// `dimension` on, a lane of the row's simdgroup each: their values (the
// combine's quotients) rounded, times the sigmoids of their gates, at the
// row's output place `place` of `hidden` and, with Table, of the
// out-projection's Table16 input, which the simdgroup writes a span of 64 at
// a time, lane l the span's elements 2l and 2l + 1, from the lanes that hold
// them.
template <uint QHeads, uint HeadDim, bool Table>
inline void relative_attention_output_quad(float4 value, device const bfloat *projection, device bfloat *hidden,
                                           device bfloat *table, device float *sums, SplashAttentionOutput place,
                                           uint query_head, uint dimension, uint lane) {
  using Row = RelativeAttentionRow<QHeads, HeadDim>;
  constexpr uint Width = QHeads * HeadDim;
  static_assert(HeadDim == 128, "a lane's four dimensions of a simdgroup's row");
  if (!place.writes)
    return;
  const bfloat4 gates = *reinterpret_cast<device const bfloat4 *>(projection + place.packed * Row::Stride +
                                                                   Row::GateOffset + query_head * HeadDim + dimension);
  const bfloat4 element(relative_attention_gated(float(bfloat(value.x)), float(gates.x)),
                        relative_attention_gated(float(bfloat(value.y)), float(gates.y)),
                        relative_attention_gated(float(bfloat(value.z)), float(gates.z)),
                        relative_attention_gated(float(bfloat(value.w)), float(gates.w)));
  *reinterpret_cast<device bfloat4 *>(hidden + place.output * Width + query_head * HeadDim + dimension) = element;
  if constexpr (Table)
#pragma unroll
    for (uint span = 0; span < 2; ++span) {
      const bfloat4 held = as_type<bfloat4>(simd_shuffle(as_type<uint2>(element), ushort(span * 16 + lane / 2)));
      gguf_sg::Table16::write(table + place.output / 8 * Width * 8,
                              sums + place.output / 8 * gguf_sg::Table16::sums_per_tile(Width), Width,
                              (query_head * HeadDim) / 64 + span, place.output % 8, lane,
                              lane % 2 ? held.z : held.x, lane % 2 ? held.w : held.y);
    }
}
