#pragma once

#include "metal/kernels/common/chunk_attention_tile.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// Only NVFP4 values pass through threadgroup memory, expanded.
template <typename CacheElement, ushort M, uint HeadDim> struct SplashSparseChunkScratch {
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  static constexpr constant uint Simdgroups = HeadDim / 32;
  static constexpr constant bool Stages = is_same<CacheElement, SplashKvNvfp4>::value;
  static constexpr constant ushort Entries = SPLASH_ATTENTION_CHUNK_LIST_STEP,
                                   Tokens = Entries * SPLASH_ATTENTION_BLOCK_TOKENS;
  static constexpr constant ushort StageTokens = 32;
  alignas(16) half weights[M * Tokens];
  alignas(16) Staged stage[Stages ? StageTokens * HeadDim : 1];
  device const typename SplashKvFormat<CacheElement>::Stored *values[Stages ? 1 : Entries];
  float reference[M];
  float sums[M];
  float rescale[M];
  float scales[M];
  float reduced[Simdgroups * M];
  atomic_uint raised[(M + 31) / 32];
};

// `active` fused rows from `first` on, none for a part past the sequence's rows. An empty list still has one written
// split, of zeros.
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
template <uint KVHeads, uint QueryHeadsPerKVHead, uint ListRows, uint Step>
inline SplashSparseChunkPart splash_sparse_chunk_part(constant SplashAttentionChunkParams &chunk, uint s,
                                                      SplashAttentionRows rows, device const uint *counts, uint kv_head,
                                                      uint part) {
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

// Dimensions 4 run to 4 run + 3 of a token's keys.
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

// A lane's 16 bytes of an INT8 block's dimensions 32 run on, or zeros; dimension y + 8 k goes to elements at[k] on.
// Unsigned they are 128 higher.
template <typename Byte = int8_t, class Operand>
__attribute__((always_inline)) inline void splash_sparse_load_block(thread Operand &operand, ushort4 at,
                                                                    device const int8_t *block, uint run, ushort y) {
  uint4 words = block ? reinterpret_cast<device const uint4 *>(block)[run * 8 + y] : uint4(0);
  if constexpr (is_same<Byte, uint8_t>::value) words ^= 0x80808080u;
#pragma unroll
  for (ushort k = 0; k < 4; ++k) {
    const vec<Byte, 4> tokens = as_type<vec<Byte, 4>>(words[k]);
#pragma unroll
    for (ushort i = 0; i < 4; ++i)
      operand[at[k] + i] = tokens[i];
  }
}
template <ushort StageTokens, typename Byte = int8_t, class Operand>
__attribute__((always_inline)) inline void
splash_sparse_load_values(thread Operand &operand, device const int8_t *const threadgroup *blocks, uint run,
                          ushort2 at) {
#pragma unroll
  for (ushort t = 0; t < StageTokens / 16; ++t)
    splash_sparse_load_block<Byte>(operand, ushort4(0, 4, 8, 12) + 16 * t, blocks[4 * t + at.x / 4], run, at.y);
}

// Without a list the split covers all blocks of its history. A row sees a token if the block's entry has the row's bit
// set and the token is not past the row. A Located split reads spilled blocks from `location_pages` via `locations`.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, typename CacheElement, bool Located = false>
inline void splash_sparse_chunk_split(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const uint *lists, constant SplashAttentionChunkParams &chunk,
    constant ulong *page_tables, uint s, SplashAttentionRows rows, uint kv_head, SplashSparseChunkPart part, uint split,
    threadgroup SplashSparseChunkScratch<CacheElement, SPLASH_ATTENTION_LIST_ROWS * QueryHeadsPerKVHead, HeadDim> &scratch,
    ushort lane, ushort simd_group, device const uint *locations = nullptr,
    device const SplashKvPage *location_pages = nullptr) {
  using Lanes = MatmulLaneQuads;
  // Slices of 32 dimensions: 64 would need more registers than a lane has.
  constexpr ushort ListRows = SPLASH_ATTENTION_LIST_ROWS, M = ListRows * QueryHeadsPerKVHead, D = HeadDim, Slice = 32;
  using Scratch = SplashSparseChunkScratch<CacheElement, M, D>;
  using Staged = typename Scratch::Staged;
  constexpr ushort Tokens = Scratch::Tokens, StageTokens = Scratch::StageTokens, OwnRows = M / 8;
  constexpr ushort BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS, OwnEntries = Scratch::Entries / Scratch::Simdgroups;
  constexpr uint PageBlocks = SplashKvPageTokens / BlockTokens;
  constexpr float ScoreScale = splash_attention_scale<HeadDim>() * SplashLog2E;
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales, Stages = Scratch::Stages;
  constexpr bool InBlocks = splash_kv_in_blocks<CacheElement, true>();
  static_assert(OwnEntries * BlockTokens == 16 && ListRows <= SPLASH_ATTENTION_BLOCK_ROW_BITS,
                "a simdgroup scores four blocks, whose entries have a bit a row");
  constant SplashAttentionParams &params = chunk.attention;
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint begin = split * part.entries_per_split, end = min(part.entries, begin + part.entries_per_split);
  device const uint *list = sequence.block_stride ? lists + ulong(part.list) * sequence.block_stride : nullptr;
  device const uint *entry_locations =
      Located && sequence.block_stride ? locations + ulong(part.list) * sequence.block_stride : nullptr;
  const uint history = splash_sparse_history_blocks(part.first_position, part.active_rows);
  device bfloat *part_queries =
      queries + ((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride) * QueryHeadsPerKVHead +
                 part.first) * D;
  // The lane's sums are of rows y + 8 r of the part, each for the four tokens of the simdgroup's entry `own`.
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, own = x / BlockTokens, thread_index = simd_group * 32 + lane;
  if (thread_index < M) {
    scratch.reference[thread_index] = -INFINITY;
    scratch.sums[thread_index] = 0.0f;
  }
  splash_chunk_set_raised<M>(scratch, ~0u, thread_index);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, 16, Slice, false, !InBlocks, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, StageTokens, false, InBlocks, false, matmul2d_descriptor::mode::multiply_accumulate);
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
  using Loaded = decltype(pv.template get_right_input_cooperative_tensor<half, Staged, float>());
  using Values = conditional_t<Stages, decltype(values), Loaded>;
  auto running = pv.template get_destination_cooperative_tensor<decltype(staged_weights(0)), Values, float>();
#pragma unroll
  for (ushort e = 0; e < M; ++e)
    running[e] = 0.0f;

  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(params.kv, kv_head);
  // `held` is false past the split's entries and the part's history, so that no list reads beyond its page table.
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
    if constexpr (Located) {
      const uint location = result.held && entry_locations ? entry_locations[index] : SPLASH_ATTENTION_PAGED;
      const bool paged = location == SPLASH_ATTENTION_PAGED;
      result.place = ushort((paged ? block : location) % PageBlocks) * BlockTokens;
      result.page = addressing.page(
          result.held ? (paged ? page_table[block / PageBlocks]
                               : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS])
                      : location_pages[0]);
    } else {
      result.place = ushort(block % PageBlocks) * BlockTokens;
      result.page = addressing.page(page_table[result.held ? block / PageBlocks : 0]);
    }
    return result;
  };
  // A thread expands 64 bytes of a token, zeros past the entries held.
  const auto stage_values = [&](uint first, ushort stage) __attribute__((always_inline)) {
    if constexpr (Stages) {
      constexpr uint ScaleBlock = SplashKvFormat<CacheElement>::ScaleBlock, Pieces = 32 / ScaleBlock;
      constexpr ushort TokenThreads = D * sizeof(Staged) / 64;
      const ushort row = thread_index / TokenThreads, piece = thread_index % TokenThreads;
      const ushort token = stage * StageTokens + row;
      const Block block = resolve(first + token / BlockTokens);
      const uint page_token = block.place + token % BlockTokens;
      threadgroup uint4 *target = reinterpret_cast<threadgroup uint4 *>(scratch.stage + row * D) + piece * 4;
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
    }
  };

  // Read by runs of four dimensions: under shader validation single ones left wrong rows on macOS 26 and 27.
  // An entry past the split's weighs nothing and reads the step's first, whose values are finite.
  const auto load_values = [&](ushort first, thread Loaded &loaded) __attribute__((always_inline)) {
    if constexpr (InBlocks) {
      splash_sparse_load_values<StageTokens>(loaded, scratch.values + first / BlockTokens, simd_group, at);
    } else {
#pragma unroll
      for (ushort e = 0; e < StageTokens; e += Lanes::Run) {
        const auto index = loaded.get_multidimensional_index(e);
        const ushort token = first + ushort(index[1]);
        const vec<Staged, 4> run = *reinterpret_cast<device const vec<Staged, 4> *>(
            scratch.values[token / BlockTokens] + token % BlockTokens * D + simd_group * 32 + ushort(index[0]));
#pragma unroll
        for (ushort i = 0; i < 4; ++i)
          loaded[e + i] = run[i];
      }
    }
  };

  // The first step sets every reference; one with a weight past the limit adds nothing and runs again, raising it.
  bool raise = true;
  for (uint first = begin; first < end;) {
    auto scores = qk.template get_destination_cooperative_tensor<decltype(query_slice(0)), Keys, float>();
#pragma unroll
    for (ushort e = 0; e < M / 2; ++e)
      scores[e] = 0.0f;
    if constexpr (InBlocks) {
      const Block block = resolve(first + simd_group * OwnEntries + own);
      device const int8_t *keys_of = block.held ? block.page.keys + block.place * D : nullptr;
#pragma clang loop unroll(disable)
      for (ushort dimension = 0; dimension < D; dimension += Slice) {
        auto keys = qk.template get_right_input_cooperative_tensor<bfloat, Staged, float>();
        splash_sparse_load_block(keys, ushort4(0, 4, 8, 12), keys_of, dimension / 32, y);
        auto slice = query_slice(dimension);
        qk.run(slice, keys, scores);
      }
    } else {
      // The lane's right operand: tokens y and y + 8, at dimensions x to x + 3 of every sixteen.
      const uint entry = first + simd_group * OwnEntries + y / BlockTokens;
      const Block near = resolve(entry), far = resolve(entry + 8 / BlockTokens);
      const ushort token = y % BlockTokens;
#pragma clang loop unroll(disable)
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
    if constexpr (!Stages)
      if (y == 0) {
        const Block read = block.held ? block : resolve(first);
        scratch.values[simd_group * OwnEntries + own] = read.page.values + read.place * D;
      }
    const uint attending = block.held ? block.entry : 0u;
    const uint4 tokens = (block.entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + uint4(0, 1, 2, 3);
    // Which of the block's tokens row r of the lane sees.
    const auto seen = [&](ushort r) __attribute__((always_inline)) {
      const uint row = min(uint(y + 8 * r) / QueryHeadsPerKVHead, part.active_rows - 1);
      return tokens <= part.first_position + row && bool4((attending >> row) & 1u);
    };
    // Scores in powers of two.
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
      // A row no earlier block named has no reference: its infinite weights must raise it even where their scales are 0.
      const float largest = max(max(max(scale.x, scale.y), max(scale.z, scale.w)), SplashChunkLeastValueScale);
      if (!raise && added[r] * largest >= SplashChunkMostWeight)
        atomic_fetch_or_explicit(&scratch.raised[splash_chunk_raised_word<M>(row)],
                                 1u << splash_chunk_raised_place<M>(row), memory_order_relaxed);
    }
    splash_chunk_reduce_weights<M>(scratch, added, at, simd_group);
    if (Stages)
      stage_values(first, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && splash_chunk_raises<M>(scratch)) {
      raise = true;
      continue;
    }
    raise = false;
    splash_chunk_sum_weights<M>(scratch, thread_index);
#pragma clang loop unroll(disable)
    for (ushort stage = 0; stage < Tokens / StageTokens; ++stage) {
      if (stage) {
        if (first + stage * (StageTokens / BlockTokens) >= end)
          break;
        if (Stages) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          stage_values(first, stage);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      auto weights = staged_weights(stage);
      if constexpr (Stages) {
        pv.run(weights, values, running);
      } else {
        auto loaded = pv.template get_right_input_cooperative_tensor<half, Staged, float>();
        load_values(stage * StageTokens, loaded);
        pv.run(weights, loaded, running);
      }
    }
    // The next step overwrites the weights and values, so every lane must be past the products.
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

constant constexpr float SplashPairCode = 127 * 256 + 127;
inline void splash_pair_bytes(float4 code, thread char4 &high, thread char4 &low) {
  const int4 value = int4(code), upper = (value + 128) >> 8;
  high = char4(upper);
  low = char4(value - upper * 256);
}

// Int8: one product of both rows' heads, of 8-bit queries and unsigned 8-bit weights. Otherwise a product a row, whose
// rows are the heads' high and low bytes.
template <uint QueryHeadsPerKVHead, uint HeadDim, bool Int8> struct SplashSparsePairScratch {
  static constexpr constant ushort Rows = SPLASH_ATTENTION_PAIR_ROWS, Heads = QueryHeadsPerKVHead, M = 2 * Heads;
  static constexpr constant ushort Simdgroups = HeadDim / 32, Products = Int8 ? 1 : Rows;
  static constexpr constant ushort Entries = Int8 ? SPLASH_ATTENTION_INT8_LIST_STEP : SPLASH_ATTENTION_PAIR_LIST_STEP;
  static constexpr constant ushort Tokens = Entries * SPLASH_ATTENTION_BLOCK_TOKENS;
  using Weight = conditional_t<Int8, uint8_t, int8_t>;
  using Sum = conditional_t<Int8, float2, float>;  // of a row's weights and, in Int8, of their codes
  // [row][high bytes, low bytes][head][token], in Int8 [row][head][token], and the queries' codes alike.
  alignas(16) Weight weights[Products * M * Tokens];
  alignas(16) int8_t codes[Products * M * HeadDim];
  device const int8_t *blocks[Entries];
  float scales[Rows * Heads];
  float heights[Simdgroups * Rows * Heads];
  Sum added[Simdgroups * Rows * Heads];
  uint wants[Simdgroups];
};

// Two rows over the same INT8 K/V.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, bool Int8, bool Located = false>
inline void splash_sparse_pair_split(device bfloat *queries, device float *partials, device float *statistics,
                                     device const bfloat *packed_qkv, device bfloat *hidden, device const uint *lists,
                                     constant SplashAttentionChunkParams &chunk, constant ulong *page_tables, uint s,
                                     SplashAttentionRows rows, uint kv_head, SplashSparseChunkPart part, uint split,
                                     threadgroup SplashSparsePairScratch<QueryHeadsPerKVHead, HeadDim, Int8> &scratch,
                                     ushort lane, ushort simd_group, device const uint *locations = nullptr,
                                     device const SplashKvPage *location_pages = nullptr) {
  using Lanes = MatmulLaneQuads;
  using Scratch = SplashSparsePairScratch<QueryHeadsPerKVHead, HeadDim, Int8>;
  using Weight = typename Scratch::Weight;
  constexpr ushort R = Scratch::Rows, G = Scratch::Heads, M = Scratch::M, D = HeadDim, Tokens = Scratch::Tokens;
  constexpr ushort Simdgroups = Scratch::Simdgroups, OwnEntries = Scratch::Entries / Simdgroups, Runs = OwnEntries / 4;
  constexpr ushort OwnTokens = 4 * OwnEntries, StageTokens = 64, BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint PageBlocks = SplashKvPageTokens / BlockTokens;
  constexpr float ScoreScale = splash_attention_scale<HeadDim>() * SplashLog2E;
  constexpr float None = -0x1p100f, Code = Int8 ? 127.0f : SplashPairCode, WeightCode = Int8 ? 255.0f : Code;
  static_assert(G == 8 && D == 256, "a lane holds a head's bytes of each row");
  constant SplashAttentionParams &params = chunk.attention;
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint begin = split * part.entries_per_split, end = min(part.entries, begin + part.entries_per_split);
  device const uint *list = sequence.block_stride ? lists + ulong(part.list) * sequence.block_stride : nullptr;
  device const uint *entry_locations =
      Located && sequence.block_stride ? locations + ulong(part.list) * sequence.block_stride : nullptr;
  const uint history = splash_sparse_history_blocks(part.first_position, part.active_rows);
  device bfloat *part_queries =
      queries + ((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride) * G + part.first) * D;
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, own = x / BlockTokens;
  for (ushort q = simd_group; q < R * G; q += Simdgroups) {
    bfloat4 query[2];
    float largest = 0.0f;
    bool finite = true;
#pragma unroll
    for (ushort k = 0; k < 2; ++k) {
      query[k] = reinterpret_cast<device const bfloat4 *>(part_queries + q * D)[lane + 32 * k];
      const float4 value = abs(float4(query[k]));
      largest = max(largest, max(max(value.x, value.y), max(value.z, value.w)));
      finite = finite && !int8_activation_not_finite(query[k]);
    }
    largest = simd_max(largest);
    const bool coded = largest > 0x1p-100f;
    const float inverse = coded ? Code / largest : 0.0f;
    threadgroup int8_t *codes = scratch.codes + (Int8 ? q : q / G * M + q % G) * D;
#pragma unroll
    for (ushort k = 0; k < 2; ++k) {
      const float4 code = clamp(rint(float4(query[k]) * inverse), -Code, Code);
      if constexpr (Int8) {
        reinterpret_cast<threadgroup char4 *>(codes)[lane + 32 * k] = char4(code);
      } else {
        char4 high, low;
        splash_pair_bytes(code, high, low);
        reinterpret_cast<threadgroup char4 *>(codes)[lane + 32 * k] = high;
        reinterpret_cast<threadgroup char4 *>(codes + G * D)[lane + 32 * k] = low;
      }
    }
    const float scale = coded ? ScoreScale * largest / Code : 0.0f;
    const uint bits = int8_activation_bits(scale, simd_all(finite));
    if (lane == 0)
      scratch.scales[q] = as_type<float>(bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, OwnTokens, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, StageTokens, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<pv_descriptor, execution_simdgroup> pv;
  const auto query_slice = [&](ushort row, ushort dimension) __attribute__((always_inline)) {
    return tensor(scratch.codes + row * (M * D) + dimension, extents<int, 32, M>(), array<int, 2>{1, D});
  };
  const auto staged_weights = [&](ushort row, ushort stage) __attribute__((always_inline)) {
    return tensor(scratch.weights + row * (M * Tokens) + stage * StageTokens, extents<int, StageTokens, M>(),
                  array<int, 2>{1, Tokens});
  };
  using Keys = decltype(qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int>());
  using Values = decltype(pv.template get_right_input_cooperative_tensor<Weight, Weight, int>());
  using Scores = decltype(qk.template get_destination_cooperative_tensor<decltype(query_slice(0, 0)), Keys, int>());
  using Sums = decltype(pv.template get_destination_cooperative_tensor<decltype(staged_weights(0, 0)), Values, int>());
  // Run j of row r's results, from the row's own product or, in Int8, from both rows' one.
  const auto joined = [](thread const auto &sums, ushort r, ushort j) __attribute__((always_inline)) {
    const ushort h = Lanes::element(Int8 ? r : 0, j, 2);
    const int4 high(sums[h], sums[h + 1], sums[h + 2], sums[h + 3]);
    if constexpr (Int8) return high;
    const ushort l = Lanes::element(1, j, 2);
    return high * 256 + int4(sums[l], sums[l + 1], sums[l + 2], sums[l + 3]);
  };
  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);
  const SplashKvAddressing<KVHeads, HeadDim, int8_t> addressing(params.kv, kv_head);

  float reference[R], total[R];
  float4 running[R][2];
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    reference[r] = None;
    total[r] = 0.0f;
    running[r][0] = running[r][1] = float4(0.0f);
  }
  for (uint first = begin; first < end; first += Scratch::Entries) {
    float4 height[R][Runs], inverse_scales[Runs];
    device const int8_t *keys_of[Runs], *values_of[Runs];
    float most[R];
    uint wants = 0;
#pragma unroll
    for (ushort r = 0; r < R; ++r)
      most[r] = None;
#pragma unroll
    for (ushort j = 0; j < Runs; ++j)
      values_of[j] = nullptr;
    const bool reads = first + simd_group * OwnEntries < end;
    if (reads) {
      float4 key_scales[Runs], value_scales[Runs];
      uint entries[Runs];
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const uint index = first + simd_group * OwnEntries + own + 4 * j;
        const uint entry = index >= end ? SplashSparseNoEntry
                           : list       ? list[index]
                                        : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | ((1u << R) - 1u);
        const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
        key_scales[j] = value_scales[j] = float4(0.0f);
        keys_of[j] = nullptr;
        entries[j] = SplashSparseNoEntry << SPLASH_ATTENTION_BLOCK_ROW_BITS;
        if (block < history) {
          SplashKvPage kv_page;
          uint place;
          if constexpr (Located) {
            const uint location = entry_locations ? entry_locations[index] : SPLASH_ATTENTION_PAGED;
            const bool paged = location == SPLASH_ATTENTION_PAGED;
            kv_page = paged ? page_table[block / PageBlocks]
                            : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
            place = (paged ? block : location) % PageBlocks * BlockTokens;
          } else {
            kv_page = page_table[block / PageBlocks];
            place = block % PageBlocks * BlockTokens;
          }
          const SplashKvPageTensors<int8_t> page = addressing.page(kv_page);
          entries[j] = entry;
          keys_of[j] = page.keys + place * D;
          values_of[j] = page.values + place * D;
          key_scales[j] = *reinterpret_cast<device const float4 *>(page.key_scales + place);
          value_scales[j] = *reinterpret_cast<device const float4 *>(page.value_scales + place);
        }
        wants |= entries[j];
      }
      if constexpr (!Int8)
        wants = simd_or(wants) & ((1u << part.active_rows) - 1u);
      Scores first_scores, second_scores;
#pragma unroll
      for (ushort e = 0; e < 8 * Runs; ++e)
        first_scores[e] = second_scores[e] = 0;
#pragma clang loop unroll(disable)
      for (ushort dimension = 0; dimension < D; dimension += 32) {
        auto keys = qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
#pragma unroll
        for (ushort j = 0; j < Runs; ++j)
          splash_sparse_load_block(keys, ushort4(0, 4, 8 * Runs, 8 * Runs + 4) + 8 * j, keys_of[j], dimension / 32, y);
        if (Int8 || wants & 1u) {
          auto slice = query_slice(0, dimension);
          qk.run(slice, keys, first_scores);
        }
        if (!Int8 && wants & 2u) {
          auto slice = query_slice(1, dimension);
          qk.run(slice, keys, second_scores);
        }
      }
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const float4 counted = max(value_scales[j], SplashChunkLeastValueScale), lift = log2(counted);
        const uint4 tokens = (entries[j] >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + uint4(0, 1, 2, 3);
        inverse_scales[j] = 1.0f / counted;
#pragma unroll
        for (ushort r = 0; r < R; ++r) {
          const bool4 seen = tokens <= part.first_position + r && bool4(entries[j] >> r & 1u);
          const float4 score = float4(r && !Int8 ? joined(second_scores, r, j) : joined(first_scores, r, j));
          height[r][j] = select(float4(None), fma(score, key_scales[j] * scratch.scales[r * G + y], lift), seen);
          most[r] = max(most[r], max(max(height[r][j].x, height[r][j].y), max(height[r][j].z, height[r][j].w)));
        }
      }
    }
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      const float largest = matmul_row_max(most[r]);
      if (x == 0)
        scratch.heights[(simd_group * R + r) * G + y] = largest;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Past the barrier no lane still reads what the last step left in these.
    if (!Int8 && lane == 0)
      scratch.wants[simd_group] = wants;
    if (y == 0)
#pragma unroll
      for (ushort j = 0; j < Runs; ++j)
        scratch.blocks[simd_group * OwnEntries + own + 4 * j] = values_of[j];
    float top[R];
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      top[r] = None;
#pragma unroll
      for (ushort g = 0; g < Simdgroups; ++g)
        top[r] = max(top[r], scratch.heights[(g * R + r) * G + y]);
      typename Scratch::Sum sum = 0.0f;
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        char4 high(0), low(0);
        if (reads) {
          const float4 weight = select(WeightCode * fast::exp2(height[r][j] - top[r]), float4(0.0f),
                                       height[r][j] == None);
          if constexpr (Int8) {
            const float4 code = rint(weight);
            sum += float2(dot(code, inverse_scales[j]), dot(code, 1.0f));
            high = as_type<char4>(uchar4(code));
          } else {
            sum += dot(weight, inverse_scales[j]);
            splash_pair_bytes(rint(weight), high, low);
          }
        }
        threadgroup Weight *place = scratch.weights + (r * (Int8 ? G : M) + y) * Tokens +
                                    (simd_group * OwnEntries + own + 4 * j) * BlockTokens;
        *reinterpret_cast<threadgroup char4 *>(place) = high;
        if constexpr (!Int8)
          *reinterpret_cast<threadgroup char4 *>(place + G * Tokens) = low;
      }
      sum = matmul_row_sum(sum);
      if (x == 0)
        scratch.added[(simd_group * R + r) * G + y] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Sums first_sums, second_sums;
#pragma unroll
    for (ushort e = 0; e < M; ++e)
      first_sums[e] = second_sums[e] = 0;
#pragma clang loop unroll(disable)
    for (ushort stage = 0; stage < Tokens / StageTokens; ++stage) {
      constexpr ushort StageGroups = StageTokens / OwnTokens;
      uint wanted = first + stage * (StageTokens / BlockTokens) < end;
      if constexpr (!Int8) {
        wanted = 0;
#pragma unroll
        for (ushort g = 0; g < StageGroups; ++g)
          wanted |= scratch.wants[stage * StageGroups + g];
      }
      if (!wanted)
        continue;
      auto values = pv.template get_right_input_cooperative_tensor<Weight, Weight, int>();
      splash_sparse_load_values<StageTokens, Weight>(values, scratch.blocks + stage * StageTokens / BlockTokens,
                                                     simd_group, at);
      if (Int8 || wanted & 1u) {
        auto weights = staged_weights(0, stage);
        pv.run(weights, values, first_sums);
      }
      if (!Int8 && wanted & 2u) {
        auto weights = staged_weights(1, stage);
        pv.run(weights, values, second_sums);
      }
    }
#pragma unroll
    for (ushort r = 0; r < R; ++r) {
      typename Scratch::Sum sum = 0.0f;
#pragma unroll
      for (ushort g = 0; g < Simdgroups; ++g)
        sum += scratch.added[(g * R + r) * G + y];
      const float next = max(reference[r], top[r]);
      const float keep = fast::exp2(reference[r] - next), add = fast::exp2(top[r] - next);
      reference[r] = next;
      int raised = 0;
      if constexpr (Int8) {
        total[r] = total[r] * keep + sum.x * add;
        raised = 128 * int(sum.y);
      } else {
        total[r] = total[r] * keep + sum * add;
      }
#pragma unroll
      for (ushort j = 0; j < 2; ++j)
        running[r][j] =
            fma(running[r][j], keep,
                float4((r && !Int8 ? joined(second_sums, r, j) : joined(first_sums, r, j)) - raised) * add);
    }
  }

  const ulong slot = part.slot + split;
#pragma unroll
  for (ushort r = 0; r < R; ++r) {
    const uint row = r * G + y;
    if (row >= part.active)
      continue;
    if (!part.writes_rows && x == 0 && simd_group == 0)
      reinterpret_cast<device float2 *>(statistics)[slot * R * G + row] = float2(reference[r] / SplashLog2E, total[r]);
    const SplashAttentionOutput output = splash_attention_output(params, s, rows, part.first / G + r);
#pragma unroll
    for (ushort j = 0; j < 2; ++j) {
      const uint column = simd_group * 32 + x + 16 * j;
      if (!part.writes_rows)
        *reinterpret_cast<device float4 *>(partials + (slot * R * G + row) * D + column) = running[r][j];
      else if (output.writes)
        splash_chunk_write_gated<KVHeads, QueryHeadsPerKVHead, HeadDim, false>(
            hidden, packed_qkv, output, kv_head * G + y, column,
            bfloat4(total[r] == 0.0f ? float4(0.0f) : running[r][j] / total[r]));
    }
  }
}

template <uint ListRows>
inline uint splash_sparse_chunk_parts(constant SplashAttentionParams &params, uint row_bound) {
  return params.last_rows ? 1 : (row_bound + ListRows - 1) / ListRows;
}

template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint ListRows, typename CacheElement, class Scratch,
          bool Located = false>
inline void splash_sparse_chunk_phase(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, device const uint *lists, device const uint *counts,
    constant SplashAttentionChunkParams &chunk, constant ulong *page_tables,
    threadgroup Scratch &scratch, uint group, ushort lane, ushort simd_group, device const uint *locations = nullptr,
    device const SplashKvPage *location_pages = nullptr) {
  constant SplashAttentionParams &params = chunk.attention;
  const uint s = chunk.place_sequence[(group / KVHeads) >> chunk.entry_shift];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint bound = chunk.window_rows ? min(sequence.row_bound, chunk.window_rows) : sequence.row_bound;
  rows.rows = min(rows.rows, bound);
  const SplashChunkPlace place =
      splash_chunk_place<KVHeads>(sequence, splash_sparse_chunk_parts<ListRows>(params, bound), group);
  const SplashSparseChunkPart part =
      splash_sparse_chunk_part<KVHeads, QueryHeadsPerKVHead, ListRows, Scratch::Entries>(
          chunk, s, rows, counts, place.kv_head, place.part);
  if (!part.active || place.split >= part.written)
    return;
  if constexpr (ListRows == SPLASH_ATTENTION_PAIR_ROWS)
    splash_sparse_pair_split<KVHeads, QueryHeadsPerKVHead, HeadDim, Scratch::Products == 1, Located>(
        queries, partials, statistics, packed_qkv, hidden, lists, chunk, page_tables, s, rows, place.kv_head, part,
        place.split, scratch, lane, simd_group, locations, location_pages);
  else
    splash_sparse_chunk_split<KVHeads, QueryHeadsPerKVHead, HeadDim, CacheElement, Located>(
        queries, partials, statistics, packed_qkv, hidden, lists, chunk, page_tables, s, rows, place.kv_head, part,
        place.split, scratch, lane, simd_group, locations, location_pages);
}

template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint ListRows, uint Step>
inline void splash_sparse_chunk_reduce_phase(
    device const float *partials, device const float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, device const uint *counts,
    constant SplashAttentionChunkParams &chunk, uint3 group, uint thread_index, threadgroup float2 *weights,
    threadgroup float *group_values) {
  constexpr uint M = ListRows * QueryHeadsPerKVHead;
  constant SplashAttentionParams &params = chunk.attention;
  const uint s = chunk.sequence;
  SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  if (chunk.window_rows)
    rows.rows = min(rows.rows, chunk.window_rows);
  const uint kv_head = group.x;
  const uint fused = group.y + (params.last_rows && rows.rows ? (rows.rows - 1) * QueryHeadsPerKVHead : 0);
  const SplashSparseChunkPart part = splash_sparse_chunk_part<KVHeads, QueryHeadsPerKVHead, ListRows, Step>(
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
