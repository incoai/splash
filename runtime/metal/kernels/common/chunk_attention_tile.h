#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/chunk_softmax.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/paged_attention_tile.h"

// A prompt chunk's attention over every page of its history
// (ops::PagedAttention, kernels/prefill/chunk_attention.metal): the pages,
// masks and reduce of paged_attention_tile.h, in tiles whose shape the
// accelerator's products set rather than a decode lane's rows.
//
// A threadgroup owns a part of a sequence, SPLASH_ATTENTION_CHUNK_PART_ROWS
// fused rows of one KV head, and a run of its pages. Its simdgroups, one per 32
// dimensions of a head, each run matmul2d on a shape the accelerator
// multiplies near its rate: 32 rows by a page's 32 tokens for the scores, 32
// rows by 32 dimensions for the values. A step takes a page a simdgroup: each
// scores its own page and takes its softmax in registers, the lanes' elements
// of the product as they lie, and leaves the weights in threadgroup memory,
// from which every simdgroup then adds all the step's pages to its dimensions
// of the running output: two barriers a step, a page a simdgroup, where the
// decode tile's loop takes three a page.
//
// A row's weights are 2^(score - reference), FP16. Its reference sets the
// largest weight of the split's first step, its value scale's power of two
// counted in, at 2^SplashChunkHead; a later weight may pass that until
// SplashChunkMostWeight, within FP16's range, where the row alone takes a
// reference from the step's largest and rescales what it holds. So a row's
// bits follow its own scores, whatever rows share its part, and the running
// maximum of the decode tile, whose every growth rescales the output, is not
// kept. FP16 holds three bits more of a weight than the BF16 the accelerator
// multiplies as fast. A weight more than 2^18 below the first step's largest
// keeps fewer bits, and one 2^29 below it none.
//
// With Int8PV (Muse Glimmer's full-history chunks, opt-in) a step's weights,
// each times its value scale, become INT8 codes instead: 0 to 127 against
// the row's largest of the step's 128 keys, which a third barrier shares
// among the simdgroups. The step's four page products then add in INT32 and
// fold into the FP32 output once, times that scale over 127. The row's sum
// still adds the FP32 weights, so only the numerator's weights are rounded.

constant constexpr uint SplashChunkRows = SPLASH_ATTENTION_CHUNK_PART_ROWS;

// Muse Glimmer's opt-in INT8 weights (PagedAttention::glimmerInt8PV): a
// step's codes [page][row][token], each (page, row)'s largest weight, from
// which every simdgroup takes a row's scale for the step, and the rows' query
// codes [row][dimension], which the other q8q chunks keep in their slot.
template <uint Pages, uint HeadDim> struct SplashChunkInt8Weights {
  int8_t codes[Pages * SplashChunkRows * SplashKvPageTokens];
  float scales[Pages * SplashChunkRows];
  alignas(16) int8_t queries[SplashChunkRows * HeadDim];
};

// A part's threadgroup memory: the step's weights [page][row][token], each
// row's reference, running sum of weights, rescale and score scale, a value a
// (page, row) for the rows' reductions over the step's simdgroups, and the rows
// whose reference a step raises, a bit each. The sums lie here, as the
// references do, and not in the lanes that score a row, whose registers lost
// some of them over the steps under macOS 27's shader validation.
template <uint HeadDim, bool Int8PV = false> struct SplashChunkScratch {
  static constexpr constant uint Simdgroups = HeadDim / 32, Pages = Simdgroups;
  using Weights = conditional_t<Int8PV, SplashChunkInt8Weights<Pages, HeadDim>,
                                half[Pages * SplashChunkRows * SplashKvPageTokens]>;
  alignas(16) Weights weights;
  float reference[SplashChunkRows];
  float sums[SplashChunkRows];
  float rescale[SplashChunkRows];
  float scales[SplashChunkRows];
  float reduced[Simdgroups * SplashChunkRows];
  atomic_uint raised[1];
  static_assert(SplashChunkRows <= 32, "a word holds the raised bit of each of a part's rows");
};

// What the chunk's tiles share from here to splash_chunk_write_rows is inlined
// into each: a call would take the running output, a lane's registers, by its
// address.

// The word of `raised` and the place in it of the bit of one of a part's M
// rows, in the row's own type, which leaves a caller's arithmetic as it was;
// and every word set to `value`, by a thread each.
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
// Whether a step raises some row's reference.
template <ushort M, class Scratch>
__attribute__((always_inline)) inline bool splash_chunk_raises(threadgroup const Scratch &scratch) {
  uint any = atomic_load_explicit(&scratch.raised[0], memory_order_relaxed);
  if (M > 32)
    any |= atomic_load_explicit(&scratch.raised[splash_chunk_raised_word<M>(M - 1)], memory_order_relaxed);
  return any;
}

// Raises the references a step asks for: each row of `raised` takes the largest
// its simdgroups left in `reduced`, no lower than it was, and what the part
// holds of every row, its sum and its running output, rescales to it.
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

// The rows' weights of a step: what a lane summed of each of its rows
// (`added`), over its simdgroup to `reduced`; and past a barrier, over the
// simdgroups to the rows' sums.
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

// A simdgroup's 32 dimensions of the running output as partials, [row]
// [dimension].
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

// A simdgroup's 32 dimensions of the running output as rows of the
// out-projection's input, of the `active` fused rows of sequence s of one KV
// head from `first` on: each times its weight in `scales` over its denominator
// in `rescale`, and gated by its query head's gate in its packed row where the
// layer is Gated, after the head's queries or with GatesAfterQueries after
// every head's (splash_attention_output_row).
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
    if constexpr (Gated) {
      constexpr uint PackedStride = (QHeads * 2 + 2 * KVHeads) * HeadDim;
      const vec<bfloat, Run> gates = *reinterpret_cast<device const vec<bfloat, Run> *>(
          packed_qkv + output.packed * PackedStride +
          (GatesAfterQueries ? (QHeads + head) * HeadDim : (head * 2 + 1) * HeadDim) + column);
#pragma unroll
      for (ushort i = 0; i < Run; ++i)
        value[i] = bfloat(float(value[i]) * splash_sigmoid(float(gates[i])));
    }
    *reinterpret_cast<device vec<bfloat, Run> *>(hidden + (output.output * QHeads + head) * HeadDim + column) = value;
  }
}

// The parts of a sequence of a KV head: its bound's, or with last_rows one, of
// its last fused rows, which hold its last row's.
template <uint QueryHeadsPerKVHead>
inline uint splash_chunk_parts(constant SplashAttentionParams &params, constant SplashAttentionSequence &sequence) {
  static_assert(QueryHeadsPerKVHead <= SplashChunkRows, "a part holds a row's query heads");
  return params.last_rows ? 1 : SPLASH_ATTENTION_CHUNK_PARTS(sequence.row_bound, QueryHeadsPerKVHead);
}

// Part `part` of sequence s of one KV head (splash_chunk_parts): the
// sequence's fused rows (`rows`, its layout entry's) from `first` on, `active`
// of them, none of a part past its rows or of a sequence that fails the
// contract, at positions from first_position to last_position; its partial
// slots from `slot` on, a split's splash_chunk_slot_stride apart; and the pages
// its rows see, whose balanced runs of pages_per_split the splits read
// (`written` of them read any), or of them the pass's, with whether an earlier
// pass left the part's state in its slot (`resumes`) and whether a later one
// takes it from there (`pauses`). Split and reduce take their parts from here,
// so they agree on every offset.
struct SplashChunkPart {
  ulong slot;
  uint first;
  uint active;
  uint first_position;
  uint last_position;
  uint page_begin;
  uint page_end;
  uint pages_per_split;
  uint written;
  bool writes_rows;
  bool resumes;
  bool pauses;
};
// The slots a split takes, of the INT8 query codes of a part or, with partials,
// of their four times as many bytes.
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
  result.writes_rows = sequence.split_count == 1;
  result.slot = ulong(sequence.first_slot) + (ulong(part) * KVHeads + kv_head) * sequence.split_count *
                                                 splash_chunk_slot_stride(result.writes_rows && passes == 1);
  return result;
}

// A page's scores of Muse Glimmer's INT8 weights (Int8PV) on a plain step,
// over four 32-input slices of 16x32x32 fragments, each page operand loaded
// once for both halves of the rows. The integer products and their order are
// the 16-input fragments', so the scores' bits too; a layer of 1,024 rows after
// 32K to 512K tokens took 2-4% less on the 64-core M5 Ultra.
template <class Key, class Scores>
__attribute__((always_inline)) inline void splash_chunk_qk32(threadgroup const int8_t *queries,
                                                             device const Key *keys, ushort2 at,
                                                             thread Scores &scores) {
  constexpr auto set = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto add =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<set, execution_simdgroup> start;
  matmul2d<add, execution_simdgroup> accumulate;
  auto q = start.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto k = start.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
  auto lo = start.template get_destination_cooperative_tensor<decltype(q), decltype(k), int>();
  auto hi = start.template get_destination_cooperative_tensor<decltype(q), decltype(k), int>();
#pragma unroll
  for (ushort d = 0; d < 128; d += 32) {
#pragma unroll
    for (ushort t = 0; t < 2; ++t)
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const char4 v = *reinterpret_cast<device const char4 *>(keys + (at.y + 8 * j) * 128 + d + 16 * t + at.x);
#pragma unroll
        for (ushort i = 0; i < 4; ++i)
          k[4 * (4 * t + j) + i] = v[i];
      }
    // Rows base to base + 15 into out, the two halves laid consecutively in
    // the 32-row scores as MatmulLaneQuads holds them.
    const auto half_rows = [&](ushort base, thread auto &out) __attribute__((always_inline)) {
#pragma unroll
      for (ushort t = 0; t < 2; ++t)
#pragma unroll
        for (ushort r = 0; r < 2; ++r) {
          const char4 v = *reinterpret_cast<threadgroup const char4 *>(
              queries + (base + at.y + 8 * r) * 128 + d + 16 * t + at.x);
#pragma unroll
          for (ushort i = 0; i < 4; ++i)
            q[4 * (2 * t + r) + i] = v[i];
        }
      if (d == 0)
        start.run(q, k, out);
      else
        accumulate.run(q, k, out);
    };
    half_rows(0, lo);
    half_rows(16, hi);
  }
#pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    scores[i] = lo[i];
    scores[i + 16] = hi[i];
  }
}

// The prompt tile runs on MatmulLaneQuads. A lane owns dimensions x to
// x + 3 of every 16, of the four tokens y + 8 j. Expand the page directly
// into the right operand, sharing each scale between its two runs.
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

// In the transposed value plane the same lane holds four adjacent tokens
// for each of four dimensions, all sharing the simdgroup's 32-wide block.
// A token past the end of a partial page cannot contribute even if a
// previous occupant left a non-finite scale there.
template <uint D, class Values>
inline void splash_q4_chunk_values(SplashKvPageTensors<SplashKvQ4> page, uint live, ushort simd_group,
                                   ushort x, ushort y, thread Values &values) {
#pragma clang fp reassociate(off) contract(off)
  constexpr ushort N = SplashKvPageTokens, Block = SplashKvFormat<SplashKvQ4>::ScaleBlock;
  static_assert(Block == 32 && N == 32);
#pragma unroll
  for (ushort t = 0; t < 2; ++t) {
    const ushort token = 16 * t + x;
    // One word holds four tokens at a dimension pair. Fetch the words
    // before the scales and select the same nibble of all four bytes at once.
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

// Split `split` of a part (`part`), of dispatch sequence s and KV head kv_head,
// over its pages. A part that writes rows puts them in the
// out-projection's input as a reduce does: gated by its query head's gate in
// its packed row where the layer is Gated (GatesAfterQueries: where the
// gates follow every head's queries), with the layer's sinks, one a query
// head, where the layer has them; another's partials and statistics
// ({reference, sum}, in the scores' natural units) go to its slot for the
// reduce, and where the part pauses, the reference in its own units, for the
// next pass. Int8Queries scores the rows' INT8 codes against INT8 keys, exact in
// int32; the codes lie in the part's own slot, which nothing else reads
// before its output, or with Int8PV in threadgroup memory.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, typename CacheElement,
          bool Int8Queries, bool GatesAfterQueries = false, bool Int8PV = false, class... Sinks>
inline void splash_attention_chunk_split(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, constant SplashAttentionChunkParams &chunk, constant ulong *page_tables, uint s,
    SplashAttentionRows rows, uint kv_head, SplashChunkPart part, uint split,
    threadgroup SplashChunkScratch<HeadDim, Int8PV> &scratch, ushort lane, ushort simd_group, Sinks... sinks) {
  using Lanes = MatmulLaneQuads;
  constexpr ushort N = SplashKvPageTokens, M = SplashChunkRows, D = HeadDim;
  constexpr ushort Pages = SplashChunkScratch<HeadDim, Int8PV>::Pages;
  constexpr ushort Run = Lanes::Run, Stride = Lanes::Stride, Runs = 32 / Stride;
  constexpr ushort OwnRows = M / 8;
  static_assert(OwnRows * Runs * Run == M, "a lane holds a row's eight tokens");
  constexpr bool Packed = is_same<CacheElement, SplashKvQ4>::value;
  static_assert(Packed || splash_kv_element_per_dimension<CacheElement>());
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  static_assert(Quantized || !Int8Queries, "INT8 queries take INT8 keys");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  constexpr bool SlotCodes = Int8Queries && !Int8PV;
  static_assert(!Int8PV || (Int8Queries && !Packed && GatesAfterQueries && Gated && !Window && KVHeads == 2 &&
                            QueryHeadsPerKVHead == 16 && HeadDim == 128 && M == 32 && N == 32),
                "INT8 weights are for Glimmer's full-history q8q chunks");
  using Score = conditional_t<Int8Queries, int, float>;
  using Few = vec<float, Run>;
  constant SplashAttentionParams &params = chunk.attention;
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
  constexpr auto pv_descriptor = matmul2d_descriptor(
      M, 32, N, false, true, false,
      Int8PV ? matmul2d_descriptor::mode::multiply : matmul2d_descriptor::mode::multiply_accumulate);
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
  // The output as it runs, from an earlier pass the part's state, read before
  // the codes below take its place in the slot.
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
  if (SlotCodes && part.resumes)
    threadgroup_barrier(mem_flags::mem_device);

  // The rows' queries, and each row's score scale in powers of two. A row past
  // the chunk's scores nothing.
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
      if constexpr (Int8PV) {
        threadgroup char4 *codes = reinterpret_cast<threadgroup char4 *>(scratch.weights.queries + row * D);
#pragma unroll
        for (ushort q = 0; q < Quads; ++q)
          codes[lane + 32 * q] = char4(int8_activation_code(float4(query[q]), block.inverse));
      } else {
        device char4 *codes = reinterpret_cast<device char4 *>(scored + row * D);
#pragma unroll
        for (ushort q = 0; q < Quads; ++q)
          codes[lane + 32 * q] = char4(int8_activation_code(float4(query[q]), block.inverse));
      }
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
  threadgroup_barrier(SlotCodes ? mem_flags::mem_threadgroup | mem_flags::mem_device : mem_flags::mem_threadgroup);

  auto query_rows = tensor(scored, extents<int, Slice, M>(), array<int, 2>{1, D});
  // Int8PV's lie in threadgroup memory.
  threadgroup int8_t *int8_pv_queries = nullptr;
  if constexpr (Int8PV)
    int8_pv_queries = scratch.weights.queries;
  const auto pv_query_rows = [&]() __attribute__((always_inline)) {
    return tensor(int8_pv_queries, extents<int, D, M>(), array<int, 2>{1, D});
  };
  using QueryRows = conditional_t<Int8PV, decltype(pv_query_rows()), decltype(query_rows)>;
  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(params.kv, kv_head);
  const SplashAttentionWholePages whole = splash_attention_whole_pages<Window>(
      part.first_position, part.last_position - part.first_position + 1, false, 0);
  // One step, a page a simdgroup from page `first` on, and whether it added
  // its pages: a step one of whose weights passed the limit adds none, and runs
  // again with `raise`. A plain step takes whole pages, each held and seen by
  // every row, and raises nothing. With every step the general one a chunk took
  // 1.4% longer on average on a 16-core M5 Pro (1 to 2,048 rows of the 35B's
  // shape), at most 4%.
  const auto step = [&](uint first, bool raise, auto general) __attribute__((always_inline)) {
    constexpr bool General = decltype(general)::value;
    // Int8PV's plain steps score in K32 slices and sum their weights past the
    // products (2-4% less at 32K-512K tokens, the same bits).
    constexpr bool Int8PVPlain = Int8PV && !General;
    const uint page = first + simd_group;
    const bool held = !General || page < page_end;
    SplashKvPageTensors<CacheElement> tensors{};
    auto scores = qk.template get_destination_cooperative_tensor<
        QueryRows, decltype(key_tokens(nullptr)), Score>();
    if (held) {
      tensors = addressing.page(page_table[page]);
      if constexpr (Packed) {
        // Bound each lane's live keys to one 32-dimension group.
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
        if constexpr (Int8PVPlain) {
          splash_chunk_qk32(int8_pv_queries, tensors.keys, at, scores);
        } else if constexpr (Int8PV) {
          auto int8_pv_rows = pv_query_rows();
          qk.run(int8_pv_rows, keys, scores);
        } else
          qk.run(query_rows, keys, scores);
      }
    }
    // The scales of the keys or values of run j of the lane's columns.
    const auto token_scales = [&](auto scales, ushort j) __attribute__((always_inline)) {
      if constexpr (Quantized)
        return *reinterpret_cast<device const Few *>(scales + x + Stride * j);
      else
        return Few(1.0f);
    };
    // Run j of the lane's scores of its row r, the part's row `row`, times
    // their keys' scales, plus `offset`, in powers of two.
    const auto scaled = [&](ushort row, ushort r, ushort j, Few scales, Few offset) __attribute__((always_inline)) {
      Few raw;
#pragma unroll
      for (ushort i = 0; i < Run; ++i)
        raw[i] = float(scores[Lanes::element(r, j, Runs) + i]);
      return fma(raw, scales * scratch.scales[row], offset);
    };
    // The tokens of run j row `row` sees.
    const auto seen = [&](ushort row, ushort j) __attribute__((always_inline)) {
      const uint last = position(row), start = splash_attention_window_start<Window>(last);
      vec<bool, Run> result;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const uint token = page * N + x + Stride * j + i;
        result[i] = token - start <= last - start;
      }
      return result;
    };
    if constexpr (General) {
      if (raise) {
        // A reference for each row that takes one, from the step's largest
        // weight of it.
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
    // A row's weights summed, and the largest value scale among the tokens it
    // sees: all of a plain step's, and of a general one's its own, so that no
    // token past its end moves its bits.
    Few folded[OwnRows][Runs];
    float step_scale[OwnRows];
    float added[OwnRows], largest_scale[General ? OwnRows : 1];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      added[r] = 0.0f;
      // Even a page of zero values can overflow the unscaled sum.
      largest_scale[General ? r : 0] = Int8PV ? SplashChunkLeastValueScale : Quantized ? 0.0f : 1.0f;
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
          using Weighted = conditional_t<Int8PV, Few, vec<half, Run>>;
          using Bits = conditional_t<Int8PV, vec<uint, Run>, vec<ushort, Run>>;
          Weighted weighted = Weighted(weight * values);
          if constexpr (General) {
            const vec<bool, Run> visible = seen(row, j);
            weight = select(Few(0.0f), weight, visible);
            // A token a row does not see weighs nothing whatever its scales
            // hold, a NaN of a request before too: by its bits, as fast math
            // may take 0 x NaN for 0.
            weighted = as_type<Weighted>(select(Bits(0), as_type<Bits>(weighted), visible));
            if constexpr (Quantized)
#pragma unroll
              for (ushort i = 0; i < Run; ++i)
                largest_scale[r] = max(largest_scale[r], visible[i] ? values[i] : 0.0f);
          }
#pragma unroll
          for (ushort i = 0; i < Run; ++i)
            added[r] += weight[i];
          if constexpr (Int8PV)
            folded[r][j] = weighted;
          else
            *reinterpret_cast<threadgroup vec<half, Run> *>(
                scratch.weights + (simd_group * M + row) * N + Stride * j + x) = weighted;
        }
      }
      // A step about to start over may have overflowed: its weights, bounded
      // by their bits, still convert. An accepted weight is far below it.
      if constexpr (Int8PV)
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r)
#pragma unroll
          for (ushort j = 0; j < Runs; ++j)
            folded[r][j] = as_type<Few>(min(as_type<uint4>(folded[r][j]), uint4(as_type<uint>(SplashChunkMostWeight))));
      if (!raise)
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r)
          if (added[r] * largest_scale[General ? r : 0] >= SplashChunkMostWeight)
            atomic_fetch_or_explicit(&scratch.raised[splash_chunk_raised_word<M>(y + 8 * r)],
                                     1u << splash_chunk_raised_place<M>(y + 8 * r), memory_order_relaxed);
    }
    if constexpr (Int8PV) {
      // Each row's largest folded weight of this simdgroup's page, then of
      // the step's pages: one scale a row for the step's four products.
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        float peak = 0.0f;
        if (held)
#pragma unroll
          for (ushort j = 0; j < Runs; ++j)
#pragma unroll
            for (ushort i = 0; i < Run; ++i)
              peak = max(peak, folded[r][j][i]);
        peak = matmul_row_max(peak);
        if (x == 0)
          scratch.weights.scales[simd_group * M + y + 8 * r] = peak;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if constexpr (Int8PVPlain)
        splash_chunk_reduce_weights<M>(scratch, added, at, simd_group);
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        const ushort row = y + 8 * r;
        float peak = 0x1p-100f;
#pragma unroll
        for (ushort p = 0; p < Pages; ++p)
          peak = max(peak, scratch.weights.scales[p * M + row]);
        step_scale[r] = peak * (1.0f / 127.0f);
        const float inverse = 127.0f / peak;
        // Nonnegative, at most 127.5: the conversion's truncation rounds.
        if (held)
#pragma unroll
          for (ushort j = 0; j < Runs; ++j)
            *reinterpret_cast<threadgroup char4 *>(scratch.weights.codes + (simd_group * M + row) * N + Stride * j +
                                                   x) = char4(fma(folded[r][j], Few(inverse), Few(0.5f)));
      }
    }
    if constexpr (!Int8PVPlain)
      splash_chunk_reduce_weights<M>(scratch, added, at, simd_group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && splash_chunk_raises<M>(scratch))
      return false;
    if constexpr (!Int8PVPlain)
      splash_chunk_sum_weights<M>(scratch, thread_index);
    if constexpr (Int8PV) {
      constexpr auto acc_descriptor =
          matmul2d_descriptor(M, 32, N, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<acc_descriptor, execution_simdgroup> accumulate;
      const auto page_codes = [&](ushort p) __attribute__((always_inline)) {
        return tensor(scratch.weights.codes + p * M * N, extents<int, N, M>(), array<int, 2>{1, N});
      };
      // The step's pages share each row's scale: their products add in
      // INT32, at most 4 * 32 * 127 * 127, and fold once.
      auto values0 = value_columns(addressing.page(page_table[first]).values + simd_group * 32 * N);
      auto codes0 = page_codes(0);
      auto product = pv.template get_destination_cooperative_tensor<decltype(codes0), decltype(values0), int>();
      pv.run(codes0, values0, product);
#pragma unroll
      for (ushort p = 1; p < Pages; ++p) {
        if (General && first + p >= page_end)
          break;
        auto values = value_columns(addressing.page(page_table[first + p]).values + simd_group * 32 * N);
        auto codes = page_codes(p);
        accumulate.run(codes, values, product);
      }
      // Independent of the products: between the last and its fold.
      if constexpr (Int8PVPlain)
        splash_chunk_sum_weights<M>(scratch, thread_index);
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r)
#pragma unroll
        for (ushort j = 0; j < Runs; ++j)
#pragma unroll
          for (ushort i = 0; i < Run; ++i) {
            const ushort e = Lanes::element(r, j, Runs) + i;
            running[e] = fma(float(product[e]), step_scale[r], running[e]);
          }
    } else
#pragma unroll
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
    // Past the products a barrier, before the lanes go on: the next step's
    // weights take these' place, and without it the driver of macOS 26.5
    // (Apple10) gave whole rows of a part wrong outputs, though nothing else
    // the lanes do from here on races by the language's rules. The step's
    // scores, of device operands, need none before their weights.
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

  // Below, partials take the codes' place, which no simdgroup then still reads.
  if (SlotCodes)
    threadgroup_barrier(mem_flags::mem_device);
  if (thread_index < M) {
    // The statistics' maximum, in the scores' natural units.
    const float sum = scratch.sums[thread_index], maximum = scratch.reference[thread_index] / SplashLog2E;
    if (part.pauses) {
      state_statistics[thread_index] = float2(scratch.reference[thread_index], sum);
    } else if (part.writes_rows) {
      // The row's weight and denominator beside its sink, as the reduce's.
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

// The KV head, part and split of threadgroup `group` of a sequence of `parts`
// parts (metal/abi/PagedAttention.h), which count the parts of a KV head first,
// then the KV heads, then the splits. Each part reads all its split's pages, so
// a chunk after a long history asks for far more than the memory gives unless
// the threadgroups that run at once read the same pages, out of the GPU's
// caches: those beside each other are parts of one KV head. With the KV heads of
// each part in turn the 27B's 2,048 rows after 32K tokens took a 12-core M6 129
// ms against 76, and its 56 rows after 128K, in six splits over BF16 pages, 29.5
// against 12.6.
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

// The split of a chunk's dispatch.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, typename CacheElement,
          bool Int8Queries, bool GatesAfterQueries = false, bool Int8PV = false, class... Sinks>
inline void splash_attention_chunk_phase(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, constant SplashAttentionChunkParams &chunk,
    constant ulong *page_tables, threadgroup SplashChunkScratch<HeadDim, Int8PV> &scratch, uint group, ushort lane,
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
                               GatesAfterQueries, Int8PV>(
      queries, partials, statistics, packed_qkv, hidden, chunk, page_tables, s, rows, kv_head, part, split, scratch,
      lane, simd_group, sinks...);
}

// The reduce of sequence chunk.sequence of the dispatch, whose parts left
// partials: a threadgroup of HeadDim threads per KV head and fused row of the
// sequence's, or with last_rows of its last row's alone, which combines the
// splits of the row's part and writes the row as the out-projection's input,
// as splash_attention_reduce_phase.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, bool GatesAfterQueries = false,
          class... Sinks>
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
  // To the combine a part is a tile of SplashChunkRows rows of one query head,
  // whose sink is this row's, and a row not written one past its active rows.
  const bfloat value = splash_attention_combine_splits<1, SplashChunkRows, HeadDim>(
      partials, statistics, output.writes ? SplashChunkRows : 0, part.written,
      part.slot / SPLASH_ATTENTION_CHUNK_CODE_SLOTS, row, thread_index, weights, group_values, (sinks + head)...);
  splash_attention_output_row<KVHeads * QueryHeadsPerKVHead, KVHeads, HeadDim, Gated, false, GatesAfterQueries>(
      value, packed_qkv, hidden, nullptr, nullptr, output.packed, output.output, head, thread_index, output.writes,
      nullptr);
}
