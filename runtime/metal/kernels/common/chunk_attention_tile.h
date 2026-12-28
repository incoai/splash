#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/chunk_softmax.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/paged_attention_tile.h"

// A threadgroup owns SPLASH_ATTENTION_CHUNK_PART_ROWS fused rows of one KV head and a run of its pages; a step reads a
// page a simdgroup.

constant constexpr uint SplashChunkRows = SPLASH_ATTENTION_CHUNK_PART_ROWS;

// The sums lie here and not in the lanes, whose registers lose some of them under macOS 27's shader validation.
template <uint HeadDim> struct SplashChunkScratch {
  static constexpr constant uint Simdgroups = HeadDim / 32, Pages = Simdgroups;
  alignas(16) half weights[Pages * SplashChunkRows * SplashKvPageTokens];
  // Weights are 2^(score - reference) in FP16, so a row's reference must keep its largest weight within range.
  float reference[SplashChunkRows];
  float sums[SplashChunkRows];
  float rescale[SplashChunkRows];
  float scales[SplashChunkRows];
  float reduced[Simdgroups * SplashChunkRows];  // [simdgroup][row]
  atomic_uint raised[1];                        // a bit per row whose reference a step raises
  static_assert(SplashChunkRows <= 32, "a word holds the raised bit of each of a part's rows");
};

// Everything down to splash_chunk_write_rows must be inlined: a call would take the running output, a lane's
// registers, by its address.

// In the row's own type, which leaves a caller's arithmetic as it was.
template <ushort M, class Row> constexpr Row splash_chunk_raised_word(Row row) { return M > 32 ? row / 32 : 0; }
template <ushort M, class Row> constexpr Row splash_chunk_raised_place(Row row) { return M > 32 ? row % 32 : row; }
template <ushort M, class Scratch>
__attribute__((always_inline)) inline void splash_chunk_set_raised(threadgroup Scratch &scratch, uint value,
                                                                   ushort thread_index) {
#pragma unroll
  for (uint word = 0; word <= splash_chunk_raised_word<M>(M - 1); ++word)
    if (thread_index == word)
      atomic_store_explicit(&scratch.raised[word], value, memory_order_relaxed);
}
template <ushort M, class Scratch>
__attribute__((always_inline)) inline bool splash_chunk_raises(threadgroup const Scratch &scratch) {
  uint any = atomic_load_explicit(&scratch.raised[0], memory_order_relaxed);
  if (M > 32)
    any |= atomic_load_explicit(&scratch.raised[splash_chunk_raised_word<M>(M - 1)], memory_order_relaxed);
  return any;
}

// Rescales each raised row's sum and running output to its new reference.
template <ushort M, class Scratch, class Running>
__attribute__((always_inline)) inline void splash_chunk_raise(threadgroup Scratch &scratch, thread Running &running,
                                                              ushort thread_index) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < M) {
    const float before = scratch.reference[thread_index];
    float largest = before;
    if ((atomic_load_explicit(&scratch.raised[splash_chunk_raised_word<M>(thread_index)], memory_order_relaxed) >>
         splash_chunk_raised_place<M>(thread_index)) & 1u)
#pragma unroll
      for (ushort g = 0; g < Scratch::Simdgroups; ++g)
        largest = max(largest, scratch.reduced[g * M + thread_index]);
    const float rescale = largest == before ? 1.0f : before == -INFINITY ? 0.0f : fast::exp2(before - largest);
    scratch.reference[thread_index] = largest;
    scratch.rescale[thread_index] = rescale;
    scratch.sums[thread_index] *= rescale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  splash_chunk_set_raised<M>(scratch, 0u, thread_index);
#pragma unroll
  for (ushort e = 0; e < M; ++e)
    running[e] *= scratch.rescale[running.get_multidimensional_index(e)[1]];
}

// Each simdgroup's sums into `reduced`, then, past a barrier, all of them into `sums`.
template <ushort M, class Scratch>
__attribute__((always_inline)) inline void splash_chunk_reduce_weights(threadgroup Scratch &scratch,
                                                                       thread const float *added, ushort2 at,
                                                                       ushort simd_group) {
#pragma unroll
  for (ushort r = 0; r < M / 8; ++r) {
    const float sum = matmul_row_sum(added[r]);
    if (at.x == 0)
      scratch.reduced[simd_group * M + at.y + 8 * r] = sum;
  }
}
template <ushort M, class Scratch>
__attribute__((always_inline)) inline void splash_chunk_sum_weights(threadgroup Scratch &scratch, ushort thread_index) {
  if (thread_index < M) {
    float sum = scratch.sums[thread_index];
#pragma unroll
    for (ushort g = 0; g < Scratch::Simdgroups; ++g)
      sum += scratch.reduced[g * M + thread_index];
    scratch.sums[thread_index] = sum;
  }
}

// A simdgroup's 32 dimensions as partials, [row][dimension].
template <ushort M, ushort D, class Running>
__attribute__((always_inline)) inline void splash_chunk_store_partials(device float *partials, thread Running &running,
                                                                       ushort simd_group) {
  constexpr ushort Run = MatmulLaneQuads::Run;
#pragma unroll
  for (ushort e = 0; e < M; e += Run) {
    const auto index = running.get_multidimensional_index(e);
    vec<float, Run> value;
#pragma unroll
    for (ushort i = 0; i < Run; ++i)
      value[i] = running[e + i];
    *reinterpret_cast<device vec<float, Run> *>(partials + index[1] * D + simd_group * 32 + index[0]) = value;
  }
}

template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, bool GatesAfterQueries, int Run>
__attribute__((always_inline)) inline void
splash_chunk_write_gated(device bfloat *hidden, device const bfloat *packed_qkv, SplashAttentionOutput output,
                         uint head, uint column, vec<bfloat, Run> value) {
  constexpr uint QHeads = KVHeads * QueryHeadsPerKVHead, PackedStride = (QHeads * 2 + 2 * KVHeads) * HeadDim;
  const vec<bfloat, Run> gates = *reinterpret_cast<device const vec<bfloat, Run> *>(
      packed_qkv + output.packed * PackedStride +
      (GatesAfterQueries ? (QHeads + head) * HeadDim : (head * 2 + 1) * HeadDim) + column);
#pragma unroll
  for (ushort i = 0; i < Run; ++i)
    value[i] = bfloat(float(value[i]) * splash_sigmoid(float(gates[i])));
  *reinterpret_cast<device vec<bfloat, Run> *>(hidden + (output.output * QHeads + head) * HeadDim + column) = value;
}

// A simdgroup's 32 dimensions as the out-projection's input. By now `scales` holds the rows' weights and `rescale`
// their denominators.
template <ushort M, uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, bool Gated, bool GatesAfterQueries = false,
          class Scratch, class Running>
__attribute__((always_inline)) inline void splash_chunk_write_rows(
    device bfloat *hidden, device const bfloat *packed_qkv, constant SplashAttentionParams &params, uint s,
    SplashAttentionRows rows, uint kv_head, uint first, uint active, threadgroup const Scratch &scratch,
    thread Running &running, ushort simd_group) {
  constexpr uint QHeads = KVHeads * QueryHeadsPerKVHead;
  constexpr ushort Run = MatmulLaneQuads::Run;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort e = 0; e < M; e += Run) {
    const auto index = running.get_multidimensional_index(e);
    const uint row = index[1], fused = first + row;
    if (row >= active)
      continue;
    const SplashAttentionOutput output = splash_attention_output(params, s, rows, fused / QueryHeadsPerKVHead);
    if (!output.writes)
      continue;
    const uint head = kv_head * QueryHeadsPerKVHead + fused % QueryHeadsPerKVHead;
    const uint column = simd_group * 32 + index[0];
    const float weight = scratch.scales[row], denominator = scratch.rescale[row];
    vec<bfloat, Run> value;
#pragma unroll
    for (ushort i = 0; i < Run; ++i)
      value[i] = bfloat(denominator > 0.0f ? weight * running[e + i] / denominator : 0.0f);
    if constexpr (Gated)
      splash_chunk_write_gated<KVHeads, QueryHeadsPerKVHead, HeadDim, GatesAfterQueries>(hidden, packed_qkv, output,
                                                                                         head, column, value);
    else
      *reinterpret_cast<device vec<bfloat, Run> *>(hidden + (output.output * QHeads + head) * HeadDim + column) = value;
  }
}

// Of a KV head; with last_rows only one, of the last fused rows.
template <uint QueryHeadsPerKVHead>
inline uint splash_chunk_parts(constant SplashAttentionParams &params, constant SplashAttentionSequence &sequence) {
  static_assert(QueryHeadsPerKVHead <= SplashChunkRows, "a part holds a row's query heads");
  return params.last_rows ? 1 : SPLASH_ATTENTION_CHUNK_PARTS(sequence.row_bound, QueryHeadsPerKVHead);
}

// Split and reduce both take a part from splash_chunk_part, so that they agree on every offset.
struct SplashChunkPart {
  ulong slot;    // of its query codes or partials
  uint first;    // among the sequence's fused rows
  uint active;   // fused rows; 0 for a part that runs nothing
  uint first_position;
  uint last_position;
  uint page_begin;
  uint page_end;
  uint pages_per_split;
  uint written;  // splits that read any page
  bool writes_rows;
  bool resumes;  // an earlier pass left its state in the slot
  bool pauses;   // a later pass takes its state from the slot
};
// One for a part's INT8 query codes, more for its partials.
inline uint splash_chunk_slot_stride(bool writes_rows) { return writes_rows ? 1 : SPLASH_ATTENTION_CHUNK_CODE_SLOTS; }

template <uint KVHeads, uint QueryHeadsPerKVHead, uint Window>
inline SplashChunkPart splash_chunk_part(constant SplashAttentionChunkParams &chunk, uint s, SplashAttentionRows rows,
                                         uint kv_head, uint part) {
  constant SplashAttentionSequence &sequence = chunk.attention.sequence[s];
  SplashChunkPart result{};
  const uint fused = rows.rows * QueryHeadsPerKVHead;
  const uint first = chunk.attention.last_rows ? fused - min(fused, SplashChunkRows) : part * SplashChunkRows;
  if (!splash_attention_contract_valid(chunk.attention, sequence) || kv_head >= KVHeads || first >= fused)
    return result;
  result.first = first;
  result.active = min(SplashChunkRows, fused - first);
  result.first_position = sequence.committed_tokens + first / QueryHeadsPerKVHead;
  result.last_position = sequence.committed_tokens + (first + result.active - 1) / QueryHeadsPerKVHead;
  result.page_begin = splash_attention_first_page<Window>(result.first_position);
  result.page_end = splash_attention_pages(result.last_position + 1);
  const uint passes = chunk.passes[s], pass_begin = chunk.pass * chunk.pass_pages;
  const uint pass_end = chunk.pass + 1 < passes ? pass_begin + chunk.pass_pages : result.page_end;
  if (chunk.pass >= passes || pass_begin >= result.page_end)
    return {};
  result.resumes = result.page_begin < pass_begin;
  result.pauses = result.page_end > pass_end;
  result.page_begin = max(result.page_begin, pass_begin);
  result.page_end = min(result.page_end, pass_end);
  const uint pages = result.page_end - result.page_begin;
  result.pages_per_split = splash_attention_pages_per_split(pages, sequence.split_count);
  result.written = (pages + result.pages_per_split - 1) / result.pages_per_split;
  result.writes_rows = sequence.split_count == 1 && !chunk.turns;
  result.slot = ulong(sequence.first_slot) + (ulong(part) * KVHeads + kv_head) * sequence.split_count *
                                                 splash_chunk_slot_stride(result.writes_rows && passes == 1);
  return result;
}

// A lane owns dimensions x to x + 3 of every 16, of the four tokens y + 8 j.
template <uint D, class Keys>
inline void splash_q4_chunk_keys(SplashKvPageTensors<SplashKvQ4> page, ushort group, ushort x, ushort y,
                                 thread Keys &keys) {
  constexpr ushort Block = SplashKvFormat<SplashKvQ4>::ScaleBlock;
  static_assert(Block == 32 && SplashKvPageTokens == 32);
#pragma unroll
  for (ushort j = 0; j < 4; ++j) {
    const ushort token = y + 8 * j;
    const half2 params = page.key_scales[token * (D / Block) + group];
#pragma unroll
    for (ushort t = 0; t < 2; ++t) {
      const ushort run = group * Block + t * 16 + x;
      const ushort codes = reinterpret_cast<device const ushort *>(page.keys + token * (D / 2))[run / 4];
      const bfloat4 values = splash_q4_expand4(codes, params);
#pragma unroll
      for (ushort i = 0; i < 4; ++i)
        keys[t * 16 + j * 4 + i] = values[i];
    }
  }
}

// The same lane here holds four adjacent tokens for each of four dimensions. Tokens past a partial page's end take no
// scale, because a previous occupant may have left a non-finite one there.
template <uint D, class Values>
inline void splash_q4_chunk_values(SplashKvPageTensors<SplashKvQ4> page, uint live, ushort simd_group,
                                   ushort x, ushort y, thread Values &values) {
#pragma clang fp reassociate(off) contract(off)
  constexpr ushort N = SplashKvPageTokens, Block = SplashKvFormat<SplashKvQ4>::ScaleBlock;
  static_assert(Block == 32 && N == 32);
#pragma unroll
  for (ushort t = 0; t < 2; ++t) {
    const ushort token = 16 * t + x;
    // One word holds four tokens at a dimension pair.
    uint packed[4];
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const ushort pair = (simd_group * Block + y + 8 * j) / 2;
      packed[j] = *reinterpret_cast<device const uint *>(page.values + pair * N + token);
    }
    float4 scales, offsets;
#pragma unroll
    for (ushort i = 0; i < 4; ++i) {
      const half2 params = token + i < live ? page.value_scales[(token + i) * (D / Block) + simd_group] : half2(0);
      scales[i] = params.x;
      offsets[i] = params.y;
    }
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const float4 codes = float4(as_type<uchar4>((packed[j] >> (4 * (y & 1))) & 0x0f0f0f0fu));
      const bfloat4 expanded = bfloat4((codes + offsets) * scales);
#pragma unroll
      for (ushort i = 0; i < 4; ++i)
        values[t * 16 + j * 4 + i] = expanded[i];
    }
  }
}

// A part that writes rows does the reduce's work too; another leaves its partials and statistics, {reference, sum}, in
// its slot for the reduce or the next pass. `tree`: a decode lane's part's.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, typename CacheElement,
          bool Int8Queries, bool GatesAfterQueries = false, bool Tree = false, class... Sinks>
inline void splash_attention_chunk_split(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, constant SplashAttentionParams &params, constant ulong *page_tables, uint s,
    SplashAttentionRows rows, uint kv_head, SplashChunkPart part, uint split, SplashAttentionTree tree,
    threadgroup SplashChunkScratch<HeadDim> &scratch, ushort lane, ushort simd_group, Sinks... sinks) {
  using Lanes = MatmulLaneQuads;
  constexpr ushort N = SplashKvPageTokens, M = SplashChunkRows, D = HeadDim;
  constexpr ushort Pages = SplashChunkScratch<HeadDim>::Pages;
  constexpr ushort Run = Lanes::Run, Stride = Lanes::Stride, Runs = 32 / Stride;
  constexpr ushort OwnRows = M / 8;
  static_assert(OwnRows * Runs * Run == M, "a lane holds a row's eight tokens");
  constexpr bool Packed = is_same<CacheElement, SplashKvQ4>::value;
  static_assert(Packed || splash_kv_element_per_dimension<CacheElement>());
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  static_assert(Quantized || !Int8Queries, "INT8 queries take INT8 keys");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  using Few = vec<float, Run>;
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint page_begin = part.page_begin + split * part.pages_per_split;
  const uint page_end = min(page_begin + part.pages_per_split, part.page_end);
  device uchar *slot = reinterpret_cast<device uchar *>(partials) +
                       (part.slot + split * splash_chunk_slot_stride(part.writes_rows)) * M * D;
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, thread_index = simd_group * 32 + lane;
  const auto position = [&](ushort row) __attribute__((always_inline)) {
    return sequence.committed_tokens + (part.first + min(uint(row), part.active - 1)) / QueryHeadsPerKVHead;
  };

  constexpr ushort Slice = Packed ? SplashKvFormat<SplashKvQ4>::ScaleBlock : D;
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, Slice, false, true, false,
                          Packed ? matmul2d_descriptor::mode::multiply_accumulate : matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, N, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<pv_descriptor, execution_simdgroup> pv;
  const auto key_tokens = [](device Staged *keys) __attribute__((always_inline)) {
    return tensor(keys, extents<int, Slice, N>(), array<int, 2>{1, D});
  };
  const auto page_weights = [](threadgroup half *weights) __attribute__((always_inline)) {
    return tensor(weights, extents<int, N, M>(), array<int, 2>{1, N});
  };
  const auto value_columns = [](device Staged *values) __attribute__((always_inline)) {
    return tensor(values, extents<int, N, 32>(), array<int, 2>{1, N});
  };
  // An earlier pass's state must be read before the query codes below take its place in the slot.
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(page_weights(nullptr)), decltype(value_columns(nullptr)), float>();
  device float *state = reinterpret_cast<device float *>(slot);
  device float2 *state_statistics =
      reinterpret_cast<device float2 *>(statistics) +
      (part.slot / SPLASH_ATTENTION_CHUNK_CODE_SLOTS + split) * SplashChunkRows;
#pragma unroll
  for (ushort e = 0; e < M; e += Run) {
    const auto index = running.get_multidimensional_index(e);
    Few value(0.0f);
    if (part.resumes)
      value = *reinterpret_cast<device const Few *>(state + index[1] * D + simd_group * 32 + index[0]);
#pragma unroll
    for (ushort i = 0; i < Run; ++i)
      running[e + i] = value[i];
  }
  if (Int8Queries && part.resumes)
    threadgroup_barrier(mem_flags::mem_device);

  // Each row's score scale, in powers of two. A row past the chunk's scores nothing.
  device bfloat *part_queries =
      queries + ((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride) * QueryHeadsPerKVHead +
                 part.first) * D;
  constexpr float ScoreScale = splash_attention_scale<HeadDim>() * SplashLog2E;
  device QueryElement *scored;
  if constexpr (Int8Queries) {
    constexpr ushort Quads = D / 128;
    scored = reinterpret_cast<device int8_t *>(slot);
    for (ushort row = simd_group; row < M; row += Pages) {
      device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(part_queries + row * D);
      bfloat4 query[Quads];
      float largest = 0.0f;
      bool finite = true;
#pragma unroll
      for (ushort q = 0; q < Quads; ++q) {
        query[q] = source[lane + 32 * q];
        const float4 value = abs(float4(query[q]));
        largest = max(largest, max(max(value.x, value.y), max(value.z, value.w)));
        finite = finite && !int8_activation_not_finite(query[q]);
      }
      const Int8Block block = int8_activation_block(simd_max(largest));
      device char4 *codes = reinterpret_cast<device char4 *>(scored + row * D);
#pragma unroll
      for (ushort q = 0; q < Quads; ++q)
        codes[lane + 32 * q] = char4(int8_activation_code(float4(query[q]), block.inverse));
      const float scale = as_type<float>(int8_activation_bits(block.scale, simd_all(finite)));
      if (lane == 0)
        scratch.scales[row] = row < part.active ? ScoreScale * scale : 0.0f;
    }
  } else {
    scored = part_queries;
    if (thread_index < M)
      scratch.scales[thread_index] = thread_index < part.active ? ScoreScale : 0.0f;
  }
  if (thread_index < M) {
    const float2 resumed = part.resumes ? state_statistics[thread_index] : float2(-INFINITY, 0.0f);
    scratch.reference[thread_index] = resumed.x;
    scratch.sums[thread_index] = resumed.y;
  }
  if (thread_index == 0)
    atomic_store_explicit(&scratch.raised[0], part.resumes ? 0u : ~0u, memory_order_relaxed);
  threadgroup_barrier(Int8Queries ? mem_flags::mem_threadgroup | mem_flags::mem_device : mem_flags::mem_threadgroup);

  auto query_rows = tensor(scored, extents<int, Slice, M>(), array<int, 2>{1, D});
  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(params.kv, kv_head);
  const SplashAttentionWholePages whole = splash_attention_whole_pages<Window>(
      part.first_position, part.last_position - part.first_position + 1, Tree, tree.anchor);
  // The rows of a decode lane's block that each of the simdgroup lane's rows sees, and its place on its path.
  uint ancestors[OwnRows], places[OwnRows];
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) {
    places[r] = position(y + 8 * r);
    ancestors[r] = ~0u;
    if (Tree && tree.rows) {
      const SplashTreeRow own = tree.rows[places[r] - tree.anchor];
      ancestors[r] = own.ancestors;
      places[r] = tree.anchor + own.depth;
    }
  }
  // False if a weight passed the limit: the step added no page and must run again with `raise`. A plain step takes only
  // whole pages that every row sees.
  const auto step = [&](uint first, bool raise, auto general) __attribute__((always_inline)) {
    constexpr bool General = decltype(general)::value;
    const uint page = first + simd_group;
    const bool held = !General || page < page_end;
    SplashKvPageTensors<CacheElement> tensors{};
    auto scores = qk.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(key_tokens(nullptr)), Score>();
    if (held) {
      tensors = addressing.page(page_table[page]);
      if constexpr (Packed) {
        // Bounds each lane's live keys to one 32-dimension group.
#pragma unroll
        for (ushort e = 0; e < M; ++e)
          scores[e] = 0.0f;
#pragma clang loop unroll(disable)
        for (ushort offset = 0; offset < D; offset += Slice) {
          auto keys = qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
          splash_q4_chunk_keys<D>(tensors, offset / Slice, x, y, keys);
          auto query = tensor(scored + offset, extents<int, Slice, M>(), array<int, 2>{1, D});
          qk.run(query, keys, scores);
        }
      } else {
        auto keys = key_tokens(tensors.keys);
        qk.run(query_rows, keys, scores);
      }
    }
    // The scales of run j of the lane's columns.
    const auto token_scales = [&](auto scales, ushort j) __attribute__((always_inline)) {
      if constexpr (Quantized)
        return *reinterpret_cast<device const Few *>(scales + x + Stride * j);
      else
        return Few(1.0f);
    };
    // Run j of the lane's scores of its row r, which is the part's row `row`, in powers of two.
    const auto scaled = [&](ushort row, ushort r, ushort j, Few scales, Few offset) __attribute__((always_inline)) {
      Few raw;
#pragma unroll
      for (ushort i = 0; i < Run; ++i)
        raw[i] = float(scores[Lanes::element(r, j, Runs) + i]);
      return fma(raw, scales * scratch.scales[row], offset);
    };
    const auto seen = [&](ushort row, ushort j) __attribute__((always_inline)) {
      const uint last = position(row), start = splash_attention_window_start<Window>(Tree ? places[row / 8] : last);
      vec<bool, Run> result;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const uint token = page * N + x + Stride * j + i;
        result[i] = token - start <= last - start &&
                    (!Tree || token < tree.anchor || ((ancestors[row / 8] >> min(token - tree.anchor, 31u)) & 1u));
      }
      return result;
    };
    if constexpr (General) {
      if (raise) {
        // From the step's largest weight of the row.
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8 * r;
          float largest = -INFINITY;
          if (held)
#pragma unroll
            for (ushort j = 0; j < Runs; ++j) {
              const Few values = max(token_scales(tensors.value_scales, j), Few(SplashChunkLeastValueScale));
              const Few keys = token_scales(tensors.key_scales, j);
              const Few score = select(Few(-INFINITY), scaled(row, r, j, keys, log2(values)), seen(row, j));
#pragma unroll
              for (ushort i = 0; i < Run; ++i)
                largest = max(largest, score[i]);
            }
          largest = matmul_row_max(largest);
          if (x == 0)
            scratch.reduced[simd_group * M + row] = largest - SplashChunkHead;
        }
        splash_chunk_raise<M>(scratch, running, thread_index);
      }
    }
    // A general step's largest value scale counts only the tokens a row sees, so that no other token moves its bits.
    float added[OwnRows], largest_scale[General ? OwnRows : 1];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      added[r] = 0.0f;
      largest_scale[General ? r : 0] = Quantized ? SplashChunkLeastValueScale : 1.0f;
    }
    if (held) {
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const Few keys = token_scales(tensors.key_scales, j), values = token_scales(tensors.value_scales, j);
        if constexpr (Quantized && !General)
#pragma unroll
          for (ushort i = 0; i < Run; ++i)
            largest_scale[0] = max(largest_scale[0], values[i]);
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8 * r;
          Few weight = fast::exp2(scaled(row, r, j, keys, Few(-scratch.reference[row])));
          vec<half, Run> weighted = vec<half, Run>(weight * values);
          if constexpr (General) {
            const vec<bool, Run> visible = seen(row, j);
            weight = select(Few(0.0f), weight, visible);
            // An unseen token's scales may hold a NaN. Clear its weight by its bits, as fast math may take 0 x NaN
            // for 0.
            weighted = as_type<vec<half, Run>>(
                select(vec<ushort, Run>(0), as_type<vec<ushort, Run>>(weighted), visible));
            if constexpr (Quantized)
#pragma unroll
              for (ushort i = 0; i < Run; ++i)
                largest_scale[r] = max(largest_scale[r], visible[i] ? values[i] : 0.0f);
          }
#pragma unroll
          for (ushort i = 0; i < Run; ++i)
            added[r] += weight[i];
          *reinterpret_cast<threadgroup vec<half, Run> *>(
              scratch.weights + (simd_group * M + row) * N + Stride * j + x) = weighted;
        }
      }
      if (!raise)
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r)
          if (added[r] * largest_scale[General ? r : 0] >= SplashChunkMostWeight)
            atomic_fetch_or_explicit(&scratch.raised[splash_chunk_raised_word<M>(y + 8 * r)],
                                     1u << splash_chunk_raised_place<M>(y + 8 * r), memory_order_relaxed);
    }
    splash_chunk_reduce_weights<M>(scratch, added, at, simd_group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && splash_chunk_raises<M>(scratch))
      return false;
    splash_chunk_sum_weights<M>(scratch, thread_index);
#pragma clang loop unroll(disable)
    for (ushort p = 0; p < Pages; ++p) {
      if (General && first + p >= page_end)
        break;
      auto weights = page_weights(scratch.weights + p * M * N);
      const auto operand = addressing.page(page_table[first + p]);
      if constexpr (Packed) {
        auto values = pv.template get_right_input_cooperative_tensor<half, bfloat, float>();
        const uint live = General ? part.last_position + 1 - (first + p) * N : N;
        splash_q4_chunk_values<D>(operand, live, simd_group, x, y, values);
        pv.run(weights, values, running);
      } else {
        auto values = value_columns(operand.values + simd_group * 32 * N);
        pv.run(weights, values, running);
      }
    }
    // The next step's weights take these' place. Without this barrier the driver of macOS 26.5 (Apple10) gives whole
    // rows of a part wrong outputs, though nothing races by the language's rules.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
  };
  // The first step sets every row's reference, which a later pass goes on from.
  const uint plain_begin = max(whole.begin, page_begin), plain_end = min(whole.end, page_end);
  bool raise = !part.resumes;
  for (uint first = page_begin; first < page_end;) {
    const bool plain = !raise && first >= plain_begin && first + Pages <= plain_end;
    raise = !(plain ? step(first, false, false_type()) : step(first, raise, true_type()));
    if (!raise)
      first += Pages;
  }

  // Partials take the codes' place below, so every simdgroup must be done reading them.
  if (Int8Queries)
    threadgroup_barrier(mem_flags::mem_device);
  if (thread_index < M) {
    // The statistics' maximum, in the scores' natural units.
    const float sum = scratch.sums[thread_index], maximum = scratch.reference[thread_index] / SplashLog2E;
    if (part.pauses) {
      state_statistics[thread_index] = float2(scratch.reference[thread_index], sum);
    } else if (part.writes_rows) {
      float weight = 1.0f, denominator = sum;
      if constexpr (sizeof...(Sinks) != 0) {
        const float sink = splash_row_sink<QueryHeadsPerKVHead>(
            part.first + thread_index, splash_group_sinks<QueryHeadsPerKVHead>(kv_head, sinks)...);
        const float row_maximum = max(maximum, sink);
        weight = fast::exp(maximum - row_maximum);
        denominator = weight * sum + fast::exp(sink - row_maximum);
      }
      scratch.scales[thread_index] = weight;
      scratch.rescale[thread_index] = denominator;
    } else {
      state_statistics[thread_index] = float2(maximum, sum);
    }
  }
  if (!part.writes_rows || part.pauses)
    splash_chunk_store_partials<M, D>(state, running, simd_group);
  else
    splash_chunk_write_rows<M, KVHeads, QueryHeadsPerKVHead, HeadDim, Gated, GatesAfterQueries>(
        hidden, packed_qkv, params, s, rows, kv_head, part.first, part.active, scratch, running, simd_group);
}

// Threadgroups count a KV head's parts first, then the KV heads, then the splits: those that run side by side must read
// the same pages, or a long history asks for more than the memory gives.
struct SplashChunkPlace {
  uint kv_head;
  uint part;
  uint split;
};
template <uint KVHeads>
__attribute__((always_inline)) inline SplashChunkPlace splash_chunk_place(constant SplashAttentionSequence &sequence,
                                                                          uint parts, uint group) {
  const uint index = group - sequence.first_tile * KVHeads, split = index / (parts * KVHeads);
  const uint place = index % (parts * KVHeads), kv_head = place / parts;
  return {.kv_head = kv_head, .part = place % parts, .split = split};
}

template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, typename CacheElement,
          bool Int8Queries, bool GatesAfterQueries = false, class... Sinks>
inline void splash_attention_chunk_phase(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, constant SplashAttentionChunkParams &chunk,
    constant ulong *page_tables, threadgroup SplashChunkScratch<HeadDim> &scratch, uint group, ushort lane,
    ushort simd_group, Sinks... sinks) {
  constant SplashAttentionParams &params = chunk.attention;
  const uint s = chunk.place_sequence[(group / KVHeads) >> chunk.entry_shift];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashChunkPlace place =
      splash_chunk_place<KVHeads>(sequence, splash_chunk_parts<QueryHeadsPerKVHead>(params, sequence), group);
  const uint kv_head = place.kv_head, split = place.split;
  const SplashChunkPart part =
      splash_chunk_part<KVHeads, QueryHeadsPerKVHead, Window>(chunk, s, rows, kv_head, place.part);
  if (!part.active || split >= part.written)
    return;
  splash_attention_chunk_split<KVHeads, QueryHeadsPerKVHead, HeadDim, Window, Gated, CacheElement, Int8Queries,
                               GatesAfterQueries>(
      queries, partials, statistics, packed_qkv, hidden, params, page_tables, s, rows, kv_head, part, split, {},
      scratch, lane, simd_group, sinks...);
}

// A threadgroup of HeadDim threads per KV head and fused row, or with last_rows per fused row of the sequence's last.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, bool GatesAfterQueries = false,
          bool Rotated = false, class... Sinks>
inline void splash_attention_chunk_reduce_phase(
    device const float *partials, device const float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, constant SplashAttentionChunkParams &chunk,
    uint3 group, uint thread_index, threadgroup float2 *weights, threadgroup float *group_values, Sinks... sinks) {
  constant SplashAttentionParams &params = chunk.attention;
  const uint s = chunk.sequence;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint kv_head = group.x;
  const uint fused = group.y + (params.last_rows && rows.rows ? (rows.rows - 1) * QueryHeadsPerKVHead : 0);
  const SplashChunkPart part = splash_chunk_part<KVHeads, QueryHeadsPerKVHead, Window>(
      chunk, s, rows, kv_head, params.last_rows ? 0 : fused / SplashChunkRows);
  const uint row = fused - part.first;
  if (row >= part.active || thread_index >= HeadDim)
    return;
  const SplashAttentionOutput output = splash_attention_output(params, s, rows, fused / QueryHeadsPerKVHead);
  const uint head = kv_head * QueryHeadsPerKVHead + fused % QueryHeadsPerKVHead;
  // To the combine a part is a tile of SplashChunkRows rows of one query head. A row that is not written counts as one
  // past its active rows.
  const bfloat value = splash_attention_combine_splits<1, SplashChunkRows, HeadDim, Rotated>(
      partials, statistics, output.writes ? SplashChunkRows : 0, part.written,
      part.slot / SPLASH_ATTENTION_CHUNK_CODE_SLOTS, row, thread_index, weights, group_values, (sinks + head)...);
  splash_attention_output_row<KVHeads * QueryHeadsPerKVHead, KVHeads, HeadDim, Gated, false, GatesAfterQueries>(
      value, packed_qkv, hidden, nullptr, nullptr, output.packed, output.output, head, thread_index, output.writes,
      nullptr);
}
