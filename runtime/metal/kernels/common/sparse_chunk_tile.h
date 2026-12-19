#pragma once

#include "metal/kernels/common/chunk_attention_tile.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// A prompt chunk's sparse attention (ops::PagedAttention,
// kernels/prefill/sparse_chunk_attention.metal): the block lists, masks and
// pages of sparse_attention_tile.h in the form of the chunk's tile
// (chunk_attention_tile.h), whose weights and references it keeps.
//
// A threadgroup owns a part of a sequence, the rows of one block list for every
// query head of a KV head (M fused rows, 32 or 48), and a run of the list's
// entries, 32 a step. Each simdgroup scores four of them alone: it loads their
// keys from their pages into the registers of the product's right operand, 32
// dimensions at a time (matmul2d(M, 16, 32)), so that no block is staged for
// its scores, and takes their softmax there. Slices of 64 left 48 rows more
// operands, scores and output than a lane has registers, and took a 12-core M6
// up to 21% longer over Flash-Next's lists. The step's values do pass through
// threadgroup memory, as many tokens at a time as 16 KiB hold, where one
// product takes the dimensions of a simdgroup from all of them
// (matmul2d(M, 32, 64), or 32 tokens staged BF16). The decode step's tile
// stages both for 32 tokens or 16, which all its simdgroups multiply together.
// A simdgroup takes 32 dimensions of the output, and a thread stages 64
// bytes of a token's values.
template <typename CacheElement, ushort M, uint HeadDim> struct SplashSparseChunkScratch {
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  static constexpr constant uint Simdgroups = HeadDim / 32;
  static constexpr constant ushort Entries = SPLASH_ATTENTION_CHUNK_LIST_STEP,
                                   Tokens = Entries * SPLASH_ATTENTION_BLOCK_TOKENS;
  static constexpr constant ushort StageTokens = Simdgroups * 32 * 64 / (HeadDim * sizeof(Staged));
  alignas(16) half weights[M * Tokens];
  alignas(16) Staged stage[StageTokens * HeadDim];
  float reference[M];
  float sums[M];
  float rescale[M];
  float scales[M];
  float reduced[Simdgroups * M];
  atomic_uint raised[(M + 31) / 32];
};

// Part `part` of sequence s of one KV head: the rows of a list, or with
// last_rows of its last row's, as fused rows from `first` on, `active` of them,
// none of a part past the sequence's rows; the position of its first row and
// its rows; its list's entries, whose runs of entries_per_split the splits take
// (`written` of them any, one for a list of none, whose rows are zero); and its
// splits' partials, from `slot` on.
struct SplashSparseChunkPart {
  ulong slot;
  uint first;
  uint active;
  uint first_position;
  uint active_rows;
  uint list;
  uint entries;
  uint entries_per_split;
  uint written;
  bool writes_rows;
};
template <uint KVHeads, uint QueryHeadsPerKVHead>
inline SplashSparseChunkPart splash_sparse_chunk_part(constant SplashAttentionChunkParams &chunk, uint s,
                                                      SplashAttentionRows rows, device const uint *counts, uint kv_head,
                                                      uint part) {
  constexpr uint ListRows = SPLASH_ATTENTION_LIST_ROWS, Step = SPLASH_ATTENTION_CHUNK_LIST_STEP;
  constant SplashAttentionSequence &sequence = chunk.attention.sequence[s];
  SplashSparseChunkPart result{};
  const uint list = chunk.attention.last_rows ? (max(rows.rows, 1u) - 1) / ListRows : part;
  const uint first_row = list * ListRows;
  if (!splash_attention_contract_valid(chunk.attention, sequence) || kv_head >= KVHeads || first_row >= rows.rows)
    return result;
  result.active_rows = min(ListRows, rows.rows - first_row);
  result.first = first_row * QueryHeadsPerKVHead;
  result.active = result.active_rows * QueryHeadsPerKVHead;
  result.first_position = sequence.committed_tokens + first_row;
  result.list = sequence.block_list + list;
  result.entries =
      splash_sparse_list_count(counts, sequence.block_stride, result.list, result.first_position, result.active_rows);
  const uint steps = max((result.entries + Step - 1) / Step, 1u);
  const uint per = (steps + sequence.split_count - 1) / sequence.split_count;
  result.entries_per_split = per * Step;
  result.written = (steps + per - 1) / per;
  result.writes_rows = sequence.split_count == 1;
  result.slot = ulong(sequence.first_slot) + (ulong(part) * KVHeads + kv_head) * sequence.split_count;
  return result;
}

// Dimensions 4 run to 4 run + 3 of a page's token's keys, as the product's right
// operand takes them.
template <uint HeadDim, typename CacheElement>
inline vec<typename SplashKvFormat<CacheElement>::Staged, 4>
splash_sparse_key_run(SplashKvPageTensors<CacheElement> page, uint token, uint run) {
  if constexpr (is_same<CacheElement, SplashKvNvfp4>::value) {
    constexpr uint ScaleBlock = SplashKvFormat<CacheElement>::ScaleBlock;
    const uint codes = reinterpret_cast<device const ushort *>(page.keys + token * (HeadDim / 2))[run];
    const uint scale_byte = page.key_scales[token * (HeadDim / ScaleBlock) + run / (ScaleBlock / 4)];
    const float scaled = splash_nvfp4_scaled_of(scale_byte);
    const uint nan = splash_nvfp4_nan_bits(scale_byte), nan2 = nan | (nan << 16);
    return as_type<bfloat4>(uint2(splash_nvfp4_pair_word(codes & 0xFFu, scaled, nan2),
                                  splash_nvfp4_pair_word(codes >> 8, scaled, nan2)));
  } else {
    return reinterpret_cast<device const vec<CacheElement, 4> *>(page.keys + token * HeadDim)[run];
  }
}

// Split `split` of a part (`part`) of dispatch sequence s and KV head kv_head
// over its run of its list's entries, or without a list (block_stride 0) of its
// history's blocks. A token counts in a row where the row's bit of its block's
// entry is set and it is not past the row. The part leaves its rows, or its
// partials and statistics, as splash_attention_chunk_split does.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, typename CacheElement>
inline void splash_sparse_chunk_split(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const uint *lists, constant SplashAttentionChunkParams &chunk,
    constant ulong *page_tables, uint s, SplashAttentionRows rows, uint kv_head, SplashSparseChunkPart part, uint split,
    threadgroup SplashSparseChunkScratch<CacheElement, SPLASH_ATTENTION_LIST_ROWS * QueryHeadsPerKVHead, HeadDim> &scratch,
    ushort lane, ushort simd_group) {
  using Lanes = MatmulLaneQuads;
  constexpr ushort ListRows = SPLASH_ATTENTION_LIST_ROWS, M = ListRows * QueryHeadsPerKVHead, D = HeadDim, Slice = 32;
  using Scratch = SplashSparseChunkScratch<CacheElement, M, D>;
  using Staged = typename Scratch::Staged;
  constexpr ushort Tokens = Scratch::Tokens, StageTokens = Scratch::StageTokens, OwnRows = M / 8;
  constexpr ushort BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS, OwnEntries = Scratch::Entries / Scratch::Simdgroups;
  constexpr uint PageBlocks = SplashKvPageTokens / BlockTokens;
  constexpr float ScoreScale = splash_attention_scale<HeadDim>() * SplashLog2E;
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  static_assert(OwnEntries * BlockTokens == 16 && ListRows <= SPLASH_ATTENTION_BLOCK_ROW_BITS,
                "a simdgroup scores four blocks, whose entries have a bit a row");
  constant SplashAttentionParams &params = chunk.attention;
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint begin = split * part.entries_per_split, end = min(part.entries, begin + part.entries_per_split);
  device const uint *list = sequence.block_stride ? lists + ulong(part.list) * sequence.block_stride : nullptr;
  const uint history = splash_sparse_history_blocks(part.first_position, part.active_rows);
  device bfloat *part_queries =
      queries + ((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride) * QueryHeadsPerKVHead +
                 part.first) * D;
  // The destination's lanes: rows y + 8 r of the part, and of each the four
  // tokens of entry `own` of the simdgroup's.
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, own = x / BlockTokens, thread_index = simd_group * 32 + lane;
  if (thread_index < M) {
    scratch.reference[thread_index] = -INFINITY;
    scratch.sums[thread_index] = 0.0f;
  }
  splash_chunk_set_raised<M>(scratch, ~0u, thread_index);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, 16, Slice, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, StageTokens, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<pv_descriptor, execution_simdgroup> pv;
  const auto query_slice = [&](ushort dimension) __attribute__((always_inline)) {
    return tensor(part_queries + dimension, extents<int, Slice, M>(), array<int, 2>{1, D});
  };
  using Keys = decltype(qk.template get_right_input_cooperative_tensor<bfloat, Staged, float>());
  const auto staged_weights = [&](ushort stage) __attribute__((always_inline)) {
    return tensor(scratch.weights + stage * StageTokens, extents<int, StageTokens, M>(), array<int, 2>{1, Tokens});
  };
  auto values = tensor(scratch.stage + simd_group * 32, extents<int, 32, StageTokens>(), array<int, 2>{1, D});
  auto running = pv.template get_destination_cooperative_tensor<decltype(staged_weights(0)), decltype(values), float>();
#pragma unroll
  for (ushort e = 0; e < M; ++e)
    running[e] = 0.0f;

  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(params.kv, kv_head);
  // An entry of the list: its block's page and place there; not `held` past
  // the split's entries, nor a block past the part's history, so that no list
  // makes it read past its page table.
  struct Block {
    uint entry;
    ushort place;
    bool held;
    SplashKvPageTensors<CacheElement> page;
  };
  const auto resolve = [&](uint index) __attribute__((always_inline)) {
    Block result;
    result.entry = index >= end ? SplashSparseNoEntry
                   : list       ? list[index]
                                : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | ((1u << ListRows) - 1u);
    const uint block = result.entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
    result.held = block < history;
    result.place = ushort(block % PageBlocks) * BlockTokens;
    result.page = addressing.page(page_table[result.held ? block / PageBlocks : 0]);
    return result;
  };
  // Stage `stage` of the values of the step from entry `first` on, 64 bytes of
  // a token a thread, zeros past the entries held.
  const auto stage_values = [&](uint first, ushort stage) __attribute__((always_inline)) {
    constexpr ushort TokenThreads = D * sizeof(Staged) / 64;
    const ushort row = thread_index / TokenThreads, piece = thread_index % TokenThreads;
    const ushort token = stage * StageTokens + row;
    const Block block = resolve(first + token / BlockTokens);
    const uint page_token = block.place + token % BlockTokens;
    threadgroup uint4 *target = reinterpret_cast<threadgroup uint4 *>(scratch.stage + row * D) + piece * 4;
    if constexpr (is_same<CacheElement, SplashKvNvfp4>::value) {
      constexpr uint ScaleBlock = SplashKvFormat<CacheElement>::ScaleBlock, Pieces = 32 / ScaleBlock;
#pragma unroll
      for (ushort b = 0; b < Pieces; ++b) {
        uint4 low = 0, high = 0;
        if (block.held)
          splash_nvfp4_expand(
              reinterpret_cast<device const uint2 *>(block.page.values + page_token * (D / 2))[piece * Pieces + b],
              block.page.value_scales[page_token * (D / ScaleBlock) + piece * Pieces + b], low, high);
        target[2 * b] = low;
        target[2 * b + 1] = high;
      }
    } else {
      device const uint4 *source = reinterpret_cast<device const uint4 *>(block.page.values + page_token * D) + piece * 4;
#pragma unroll
      for (ushort i = 0; i < 4; ++i)
        target[i] = block.held ? source[i] : uint4(0);
    }
  };

  // The first step sets every row's reference; one a weight of which passes the
  // limit adds nothing, and runs again raising it.
  bool raise = true;
  for (uint first = begin; first < end;) {
    auto scores = qk.template get_destination_cooperative_tensor<decltype(query_slice(0)), Keys, float>();
#pragma unroll
    for (ushort e = 0; e < M / 2; ++e)
      scores[e] = 0.0f;
    {
      // A lane's elements of the right operand: tokens y and y + 8 of the
      // simdgroup's sixteen, each in two entries of its own, at dimensions
      // x to x + 3 of every sixteen.
      const uint entry = first + simd_group * OwnEntries + y / BlockTokens;
      const Block near = resolve(entry), far = resolve(entry + 8 / BlockTokens);
      const ushort token = y % BlockTokens;
#pragma unroll
      for (ushort dimension = 0; dimension < D; dimension += Slice) {
        auto keys = qk.template get_right_input_cooperative_tensor<bfloat, Staged, float>();
#pragma unroll
        for (ushort t = 0; t < Slice / 16; ++t) {
          const uint run = (dimension + 16 * t + x) / 4;
          vec<Staged, 4> a(Staged(0)), b(Staged(0));
          if (near.held)
            a = splash_sparse_key_run<HeadDim, CacheElement>(near.page, near.place + token, run);
          if (far.held)
            b = splash_sparse_key_run<HeadDim, CacheElement>(far.page, far.place + token, run);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) {
            keys[8 * t + i] = a[i];
            keys[8 * t + 4 + i] = b[i];
          }
        }
        auto slice = query_slice(dimension);
        qk.run(slice, keys, scores);
      }
    }
    const Block block = resolve(first + simd_group * OwnEntries + own);
    float4 key_scales(Quantized ? 0.0f : 1.0f), value_scales(Quantized ? 0.0f : 1.0f);
    if constexpr (Quantized)
      if (block.held) {
        key_scales = *reinterpret_cast<device const float4 *>(block.page.key_scales + block.place);
        value_scales = *reinterpret_cast<device const float4 *>(block.page.value_scales + block.place);
      }
    const uint attending = block.held ? block.entry : 0u;
    const uint4 tokens = (block.entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + uint4(0, 1, 2, 3);
    // Which of the block's tokens the lane's row r sees.
    const auto seen = [&](ushort r) __attribute__((always_inline)) {
      const uint row = min(uint(y + 8 * r) / QueryHeadsPerKVHead, part.active_rows - 1);
      return tokens <= part.first_position + row && bool4((attending >> row) & 1u);
    };
    // The lane's scores of its row r, plus `offset`, in powers of two.
    const auto scaled = [&](ushort r, float4 offset) __attribute__((always_inline)) {
      const float4 raw(scores[4 * r], scores[4 * r + 1], scores[4 * r + 2], scores[4 * r + 3]);
      return fma(raw, key_scales * ScoreScale, offset);
    };
    if (raise) {
      const float4 heights = log2(max(value_scales, SplashChunkLeastValueScale));
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        const float4 score = select(float4(-INFINITY), scaled(r, heights), seen(r));
        const float largest = matmul_row_max(max(max(score.x, score.y), max(score.z, score.w)));
        if (x == 0)
          scratch.reduced[simd_group * M + y + 8 * r] = largest - SplashChunkHead;
      }
      splash_chunk_raise<M>(scratch, running, thread_index);
    }
    float added[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const ushort row = y + 8 * r;
      const bool4 visible = seen(r);
      const float4 weight = select(float4(0.0f), fast::exp2(scaled(r, float4(-scratch.reference[row]))), visible);
      const float4 scale = select(float4(0.0f), value_scales, visible);
      added[r] = weight.x + weight.y + weight.z + weight.w;
      *reinterpret_cast<threadgroup half4 *>(scratch.weights + row * Tokens +
                                             (simd_group * OwnEntries + own) * BlockTokens) = half4(weight * scale);
      // A row that no block before this step's names has no reference, and
      // weights without end of the tokens it sees, which raise it whatever
      // their scales, zeros too.
      const float largest = max(max(max(scale.x, scale.y), max(scale.z, scale.w)), SplashChunkLeastValueScale);
      if (!raise && added[r] * largest >= SplashChunkMostWeight)
        atomic_fetch_or_explicit(&scratch.raised[splash_chunk_raised_word<M>(row)],
                                 1u << splash_chunk_raised_place<M>(row), memory_order_relaxed);
    }
    splash_chunk_reduce_weights<M>(scratch, added, at, simd_group);
    stage_values(first, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && splash_chunk_raises<M>(scratch)) {
      raise = true;
      continue;
    }
    raise = false;
    splash_chunk_sum_weights<M>(scratch, thread_index);
#pragma unroll
    for (ushort stage = 0; stage < Tokens / StageTokens; ++stage) {
      if (stage) {
        if (first + stage * (StageTokens / BlockTokens) >= end)
          break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_values(first, stage);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      auto weights = staged_weights(stage);
      pv.run(weights, values, running);
    }
    // As the dense chunk's step (splash_attention_chunk_split): past the
    // products a barrier, before the lanes go on; the next step's weights and
    // values take these' place.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    first += Scratch::Entries;
  }

  const ulong slot = part.slot + split;
  if (thread_index < M) {
    if (part.writes_rows) {
      scratch.scales[thread_index] = 1.0f;
      scratch.rescale[thread_index] = scratch.sums[thread_index];
    } else {
      reinterpret_cast<device float2 *>(statistics)[slot * M + thread_index] =
          float2(scratch.reference[thread_index] / SplashLog2E, scratch.sums[thread_index]);
    }
  }
  if (part.writes_rows)
    splash_chunk_write_rows<M, KVHeads, QueryHeadsPerKVHead, HeadDim, true>(
        hidden, packed_qkv, params, s, rows, kv_head, part.first, part.active, scratch, running, simd_group);
  else
    splash_chunk_store_partials<M, D>(partials + slot * M * D, running, simd_group);
}

// The parts of a sequence of a KV head: its bound's lists, or with last_rows
// one.
inline uint splash_sparse_chunk_parts(constant SplashAttentionParams &params, constant SplashAttentionSequence &sequence) {
  return params.last_rows ? 1 : (sequence.row_bound + SPLASH_ATTENTION_LIST_ROWS - 1) / SPLASH_ATTENTION_LIST_ROWS;
}

// The split of a sparse chunk's dispatch (splash_chunk_place).
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, typename CacheElement>
inline void splash_sparse_chunk_phase(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, device const uint *lists, device const uint *counts,
    constant SplashAttentionChunkParams &chunk, constant ulong *page_tables,
    threadgroup SplashSparseChunkScratch<CacheElement, SPLASH_ATTENTION_LIST_ROWS * QueryHeadsPerKVHead, HeadDim> &scratch,
    uint group, ushort lane, ushort simd_group) {
  constant SplashAttentionParams &params = chunk.attention;
  const uint s = chunk.place_sequence[(group / KVHeads) >> chunk.entry_shift];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashChunkPlace place = splash_chunk_place<KVHeads>(sequence, splash_sparse_chunk_parts(params, sequence), group);
  const SplashSparseChunkPart part =
      splash_sparse_chunk_part<KVHeads, QueryHeadsPerKVHead>(chunk, s, rows, counts, place.kv_head, place.part);
  if (!part.active || place.split >= part.written)
    return;
  splash_sparse_chunk_split<KVHeads, QueryHeadsPerKVHead, HeadDim, CacheElement>(
      queries, partials, statistics, packed_qkv, hidden, lists, chunk, page_tables, s, rows, place.kv_head, part,
      place.split, scratch, lane, simd_group);
}

// The reduce of sequence chunk.sequence of the dispatch, whose parts left
// partials, as splash_attention_chunk_reduce_phase.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim>
inline void splash_sparse_chunk_reduce_phase(
    device const float *partials, device const float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, device const uint *counts,
    constant SplashAttentionChunkParams &chunk, uint3 group, uint thread_index, threadgroup float2 *weights,
    threadgroup float *group_values) {
  constexpr uint M = SPLASH_ATTENTION_LIST_ROWS * QueryHeadsPerKVHead;
  constant SplashAttentionParams &params = chunk.attention;
  const uint s = chunk.sequence;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint kv_head = group.x;
  const uint fused = group.y + (params.last_rows && rows.rows ? (rows.rows - 1) * QueryHeadsPerKVHead : 0);
  const SplashSparseChunkPart part = splash_sparse_chunk_part<KVHeads, QueryHeadsPerKVHead>(
      chunk, s, rows, counts, kv_head, params.last_rows ? 0 : fused / M);
  const uint row = fused - part.first;
  if (row >= part.active || thread_index >= HeadDim)
    return;
  const SplashAttentionOutput output = splash_attention_output(params, s, rows, fused / QueryHeadsPerKVHead);
  const uint head = kv_head * QueryHeadsPerKVHead + fused % QueryHeadsPerKVHead;
  const bfloat value = splash_attention_combine_splits<1, M, HeadDim>(
      partials, statistics, output.writes ? M : 0, part.written, part.slot, row, thread_index, weights, group_values);
  splash_attention_output_row<KVHeads * QueryHeadsPerKVHead, KVHeads, HeadDim, true, false>(
      value, packed_qkv, hidden, nullptr, nullptr, output.packed, output.output, head, thread_index, output.writes,
      nullptr);
}
