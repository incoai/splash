#pragma once

#include "metal/abi/RelativeAttention.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/chunk_softmax.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/paged_attention_tile.h"
#include "metal/kernels/common/relative_attention_store.h"
#include "metal/kernels/common/split_reduce.h"

// A part is up to SPLASH_RELATIVE_ATTENTION_PART_ROWS fused rows of one KV head over a run of pages. Each row has a
// softmax reference of its own, so that its bits never depend on the rows that share its part.

constant constexpr ushort SplashRelativeGroup = SPLASH_RELATIVE_ATTENTION_GROUP;
constant constexpr ushort SplashRelativeKvHeads = SPLASH_RELATIVE_ATTENTION_KV_HEADS;
constant constexpr ushort SplashRelativeHeadDim = SPLASH_RELATIVE_ATTENTION_HEAD_DIM;
constant constexpr ushort SplashRelativeQueryHeads = SPLASH_RELATIVE_ATTENTION_QUERY_HEADS;
constant constexpr ushort SplashRelativeSimdgroups = SplashRelativeHeadDim / 32;
// Distances a page's product takes: a page's 32 tokens and the 16 positions a part can span.
constant constexpr ushort SplashRelativeSpan = 48, SplashRelativeSlack = 15;
// A token past every position a sequence reaches.
constant constexpr uint SplashRelativeUnseen = 1u << 30;
static_assert(SPLASH_TARGET_VERIFY_ROWS - 1 <= SplashRelativeSlack, "a tree's depths lie within the slack");
static_assert(SPLASH_RELATIVE_ATTENTION_PART_ROWS / SPLASH_RELATIVE_ATTENTION_GROUP + 1 <= SplashRelativeSlack,
              "a chain part's positions lie within the slack");
static_assert(SplashRelativeSpan == SplashKvPageTokens + SplashRelativeSlack + 1,
              "a page's product takes its tokens' distances and the slack's");
static_assert(SPLASH_RELATIVE_ATTENTION_TABLE_PAD >= SplashRelativeSpan,
              "a page's product that starts past the table's top reads its zeros alone");

#define RELATIVE_INLINE __attribute__((always_inline))

struct RelativeAttentionRow {
  static constexpr constant uint States = SPLASH_RELATIVE_ATTENTION_STATES;
  static constexpr constant uint GateOffset = SPLASH_RELATIVE_ATTENTION_GATE_OFFSET;
  static constexpr constant uint StateOffset = SPLASH_RELATIVE_ATTENTION_STATE_OFFSET;
  static constexpr constant uint SinkOffset = SPLASH_RELATIVE_ATTENTION_SINK_OFFSET;
  static constexpr constant uint Stride = SPLASH_RELATIVE_ATTENTION_PROJECTION_STRIDE;
};

// Products of Rows fused rows, padded if fewer, in steps of Pages pages.
template <ushort M, ushort StepPages> struct RelativeAttentionForm {
  static constexpr constant ushort Rows = M, Pages = StepPages;
};

// Weights are [page][row][token], rows SplashRelativeSpan apart as the biases before them are; `raised` holds one bit
// per row whose reference a step raises.
#define RELATIVE_ATTENTION_SCRATCH_FIELDS(PageRows, Query)                      \
  static constexpr constant ushort Rows = SPLASH_RELATIVE_ATTENTION_PART_ROWS;  \
  using QueryElement = Query;                                                   \
  static_assert(Rows <= 32, "the raised rows are a word's bits");               \
  alignas(16) Query queries[Rows * SplashRelativeHeadDim];                      \
  alignas(16) bfloat states[Rows * SPLASH_RELATIVE_ATTENTION_STATES];           \
  alignas(16) half weights[PageRows * SplashRelativeSpan];                      \
  float scales[Rows];                                                           \
  float references[Rows];                                                       \
  float totals[Rows];                                                           \
  float reduced[PageRows];                                                      \
  atomic_uint raised;                                                           \
  uint arrival;
template <ushort PageRows, typename Query> struct RelativeAttentionScratch {
  RELATIVE_ATTENTION_SCRATCH_FIELDS(PageRows, Query)
};
// With the INT8 levels of one step's 4-bit keys, then of its 4-bit values.
template <ushort PageRows, typename Query, ushort Pages> struct RelativeAttentionLevelScratch {
  RELATIVE_ATTENTION_SCRATCH_FIELDS(PageRows, Query)
  static constexpr constant uint PageLevels = SplashKvPageTokens * SplashRelativeHeadDim;
  alignas(16) int8_t levels[Pages * PageLevels];
};
#undef RELATIVE_ATTENTION_SCRATCH_FIELDS
template <typename CacheElement, ushort PageRows, typename Query, ushort Pages>
using RelativeAttentionScratchOf =
    conditional_t<splash_kv_grouped<CacheElement, false>() || splash_kv_grouped<CacheElement, true>(),
                  RelativeAttentionLevelScratch<PageRows, Query, Pages>, RelativeAttentionScratch<PageRows, Query>>;

// Fused rows `first` to first + active - 1 of a sequence whose row 0 is at `origin`. With `tree` each row sits at
// its own slot from origin on and attends only its path.
struct RelativeAttentionPart {
  uint origin;
  uint first;
  uint active;
  device const SplashTreeRow *tree;

  uint row(uint fused) const { return (first + min(fused, active - 1)) / SplashRelativeGroup; }
  uint least() const { return tree ? origin : origin + row(0); }
  // One past the last slot a row of it reads.
  uint end() const { return origin + row(active - 1) + 1; }
};
// What a lane keeps of each row it scores: the first key in its window, its position, and in a tree its path.
struct RelativeAttentionRowPlace {
  uint first;
  uint position;
  uint ancestors;
};

// Partials [split][fused row][dimension] and statistics [split][fused row][reference, sum], Scratch::Rows rows a
// split; the last split to arrive combines them. Passes over a long history save and resume the state there.
struct RelativeAttentionSplits {
  device coherent(device) float *partials;
  device coherent(device) float *statistics;
  device atomic_uint *counter;
  uint split;
  uint count;
  bool resumes;
  bool pauses;
};

// Scores a part's rows over pages [page_begin, page_end) from what relative_attention_stage staged, then calls
// finish(running, sums, reference). `low` adds the bias table's second plane.
template <ushort M, ushort Pages, uint Window, bool Tree, class Lanes, typename CacheElement, class Scratch,
          class Finish>
RELATIVE_INLINE inline void relative_attention_pages(
    device bfloat *table, bool low, device const SplashKvPage *page_table, SplashKvLayer kv, uint kv_head,
    RelativeAttentionPart part, uint page_begin, uint page_end, RelativeAttentionSplits splits,
    threadgroup Scratch &scratch, ushort lane, ushort sg, Finish finish) {
  using QueryElement = typename Scratch::QueryElement;
  constexpr ushort N = SplashKvPageTokens, D = SplashRelativeHeadDim, S = SPLASH_RELATIVE_ATTENTION_STATES;
  constexpr ushort Bands = SplashRelativeSimdgroups / Pages, Scored = M / Bands;
  constexpr ushort Span = SplashRelativeSpan;
  constexpr ushort Run = Lanes::Run, Stride = Lanes::Stride, Runs = N / Stride, SpanRuns = Span / Stride;
  // Those of the running output, y + 8 q, and the ones among them that the lane scores.
  constexpr ushort HeldRows = M / 8, OwnRows = Scored / 8;
  static_assert(Scored * Bands == M && OwnRows * 8 == Scored, "the simdgroups share a step's rows out evenly");
  static_assert(Bands * Pages == SplashRelativeSimdgroups, "the simdgroups share a step's pages out evenly");
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  using Planes = SplashKvPlanes<CacheElement>;
  constexpr bool KeyLevels = splash_kv_grouped<CacheElement, false>();
  constexpr bool ValueLevels = splash_kv_grouped<CacheElement, true>();
  using KeyOperand = conditional_t<KeyLevels, threadgroup int8_t *, device typename Planes::Key *>;
  using ValueOperand = conditional_t<ValueLevels, threadgroup int8_t *, device typename Planes::Value *>;
  static_assert(splash_kv_element_per_dimension<CacheElement>() || Planes::Rotated,
                "a part reads one element a dimension");
  static_assert(Quantized || is_same_v<QueryElement, bfloat>, "INT8 queries take INT8 keys");
  static_assert(!Planes::Rotated || is_same_v<QueryElement, bfloat>, "a rotated format's keys take bf16 queries");
  using Score = conditional_t<is_same_v<QueryElement, int8_t>, int, float>;
  using Few = vec<float, Run>;
  using FewHalf = vec<half, Run>;
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, band = sg % Bands, slot = sg / Bands;
  const auto scored_row = [&](ushort r) RELATIVE_INLINE { return ushort(y + 8 * (band * OwnRows + r)); };
  const uint least = part.least();
  RelativeAttentionRowPlace place[OwnRows];
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) {
    const uint row = part.row(scored_row(r));
    place[r].position = part.origin + row;
    place[r].ancestors = 0;
    if (Tree && part.tree) {
      const SplashTreeRow own = part.tree[row];
      place[r].position = part.origin + own.depth;
      place[r].ancestors = own.ancestors;
    }
    place[r].first = splash_attention_window_start<Window>(place[r].position);
  }

  constexpr auto qk_descriptor =
      matmul2d_descriptor(Scored, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto bias_descriptor =
      matmul2d_descriptor(Scored, Span, S, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto low_descriptor =
      matmul2d_descriptor(Scored, Span, S, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, N, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<bias_descriptor, execution_simdgroup> bias;
  matmul2d<low_descriptor, execution_simdgroup> bias_low;
  matmul2d<pv_descriptor, execution_simdgroup> pv;
  auto query_rows = tensor(scratch.queries + band * Scored * D, extents<int, D, Scored>(), array<int, 2>{1, D});
  auto state_rows = tensor(scratch.states + band * Scored * S, extents<int, S, Scored>(), array<int, 2>{1, S});
  const auto key_tokens = [](KeyOperand keys) RELATIVE_INLINE {
    return tensor(keys, extents<int, D, N>(), array<int, 2>{1, D});
  };
  const auto table_rows = [](device bfloat *from) RELATIVE_INLINE {
    return tensor(from, extents<int, S, Span>(), array<int, 2>{1, S});
  };
  const auto page_weights = [](threadgroup half *weights) RELATIVE_INLINE {
    return tensor(weights, extents<int, N, M>(), array<int, 2>{1, Span});
  };
  const auto value_columns = [](ValueOperand values) RELATIVE_INLINE {
    return tensor(values, extents<int, N, 32>(), array<int, 2>{1, N});
  };
  auto running = pv.template get_destination_cooperative_tensor<decltype(page_weights(nullptr)),
                                                                decltype(value_columns(nullptr)), float>();
#pragma unroll
  for (ushort e = 0; e < Lanes::elements(HeldRows, Runs); ++e) running[e] = 0.0f;
  float sums[OwnRows];
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) sums[r] = 0.0f;
  float reference[HeldRows];
#pragma unroll
  for (ushort q = 0; q < HeldRows; ++q) reference[q] = -INFINITY;
  if (splits.resumes) {
    // A row's sum goes to only one of the lanes that add it up.
#pragma unroll
    for (ushort q = 0; q < HeldRows; ++q) {
      const ushort row = y + 8 * q;
      reference[q] = splits.statistics[2 * row];
      if (x == 0 && slot == 0 && q / OwnRows == band) sums[q % OwnRows] = splits.statistics[2 * row + 1];
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const Few few = *reinterpret_cast<device const coherent(device) Few *>(splits.partials + uint(row) * D +
                                                                               sg * 32 + x + Stride * j);
#pragma unroll
        for (ushort i = 0; i < Run; ++i) running[Lanes::element(q, j, Runs) + i] = few[i];
      }
    }
    if (sg == 0 && lane == 0) atomic_store_explicit(&scratch.raised, 0u, memory_order_relaxed);
  }
  // The rows whose weights passed the limit in the step before; every row before the first step.
  uint raised = ~0u;
  bool opening = true;
  // Orders the staged rows, and a decode step's K/V stored by threads of this threadgroup, before the loads below.
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  const SplashKvAddressing<SplashRelativeKvHeads, D, CacheElement> addressing(kv, kv_head);
  const auto levels_of = [&](ushort p) RELATIVE_INLINE -> threadgroup int8_t * {
    if constexpr (KeyLevels || ValueLevels) return scratch.levels + p * Scratch::PageLevels;
    else return nullptr;
  };
  // Expands the 4-bit keys or Values of a step's pages, of which those past the run's end repeat its last.
  const auto expand = [&](uint first, auto of_values) RELATIVE_INLINE {
#pragma unroll
    for (ushort p = 0; p < Pages; ++p) {
      const SplashKvPageTensors<CacheElement> page = addressing.page(page_table[min(first + p, page_end - 1)]);
      if constexpr (ValueLevels)
        if constexpr (decltype(of_values)::value)
          splash_kv_expand_values<D>(page.values, levels_of(p), sg * 32 + lane);
      if constexpr (KeyLevels)
        if constexpr (!decltype(of_values)::value)
          splash_kv_expand_keys<D>(page.keys, levels_of(p), sg * 32 + lane);
    }
  };
  // Returns false, adding nothing, if a weight passed the limit; the step then runs again with `raise`.
  // A plain step takes whole pages seen by every row; one without biases lies past every row's extent.
  const auto step = [&](uint first, bool raise, auto general, auto biased) RELATIVE_INLINE {
    constexpr bool General = decltype(general)::value, Biased = decltype(biased)::value;
    // Pages past the run's end read its last page as tokens no row sees: branches around them spill registers.
    const uint page = first + slot;
    const bool held = !General || page < page_end;
    const uint token_start = held ? page * N : SplashRelativeUnseen;
    const SplashKvPageTensors<CacheElement> tensors = addressing.page(page_table[held ? page : page_end - 1]);
    if constexpr (KeyLevels) {
      expand(first, false_type());
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The distance of the page's first column of biases; in a tree, at least that of the longest path.
    const int top = max(int(least) - int(token_start), 0) + SplashRelativeSlack;
    threadgroup half *own = scratch.weights + (slot * M + band * Scored) * Span;
    auto scores = qk.template get_destination_cooperative_tensor<decltype(query_rows), decltype(key_tokens(nullptr)),
                                                                 Score>();
    // FP16 costs a weight at most a factor of e^(1/128) for biases up to 32.
    half kept[Lanes::elements(OwnRows, SpanRuns)];
    if constexpr (Biased) {
      const int from = max(int(SPLASH_RELATIVE_ATTENTION_TABLE_TOP) - top, 0);
      auto window = table_rows(table + from * S);
      auto mixed = bias.template get_destination_cooperative_tensor<decltype(state_rows), decltype(window), float>();
      bias.run(state_rows, window, mixed);
      if (low) {
        auto low_window = table_rows(table + (SPLASH_RELATIVE_ATTENTION_TABLE_ROWS + from) * S);
        bias_low.run(state_rows, low_window, mixed);
      }
#pragma unroll
      for (ushort e = 0; e < Lanes::elements(OwnRows, SpanRuns); ++e) kept[e] = half(mixed[e]);
    }
    auto keys = key_tokens(splash_kv_operand<KeyLevels>(tensors.keys, levels_of(slot)));
    qk.run(query_rows, keys, scores);
    // Not redundant: without it macOS 26.5's driver miscomputes a step whose products read threadgroup memory and
    // whose lanes then write other threadgroup memory. A General part's first step follows the staging's barrier.
    // Values take their keys' place once every simdgroup has read those.
    if (!General || !opening || KeyLevels) threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (ValueLevels) expand(first, true_type());
    // Run j of the lane's scores of its row r, biased, in powers of two.
    Few score[OwnRows * Runs];
    if constexpr (Biased) {
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r)
#pragma unroll
        for (ushort j = 0; j < SpanRuns; ++j) {
          FewHalf few;
#pragma unroll
          for (ushort i = 0; i < Run; ++i) few[i] = kept[Lanes::element(r, j, SpanRuns) + i];
          *reinterpret_cast<threadgroup FewHalf *>(own + (y + 8 * r) * Span + x + Stride * j) = few;
        }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      Few keys = 1.0f;
      if constexpr (Quantized) keys = *reinterpret_cast<device const Few *>(tensors.key_scales + x + Stride * j);
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        Few raw, added = 0.0f;
#pragma unroll
        for (ushort i = 0; i < Run; ++i) raw[i] = float(scores[Lanes::element(r, j, Runs) + i]);
        if constexpr (Biased) {
#pragma unroll
          for (ushort i = 0; i < Run; ++i) {
            const uint token = token_start + x + Stride * j + i;
            int distance = int(place[r].position) - int(token);
            if constexpr (Tree && General)
              if (part.tree && token >= part.origin) {
                const uint before = (1u << min(token - part.origin, 31u)) - 1u;
                distance = int(place[r].position - part.origin) - int(popcount(place[r].ancestors & before));
              }
            // A plain step's columns lie in [0, Span) unclamped: its page ends before the part's least position,
            // and its rows lie within the slack.
            const int column = General ? clamp(top - distance, 0, int(Span) - 1) : top - distance;
            added[i] = float(own[(y + 8 * r) * Span + column]);
          }
          added *= SplashLog2E;
        }
        score[r * Runs + j] = fma(raw, keys * scratch.scales[scored_row(r)], added);
      }
    }
    // The weights replace the biases in the same memory, so every lane must have read its biases.
    if constexpr (Biased) simdgroup_barrier(mem_flags::mem_threadgroup);
    // The tokens of run j row r sees.
    const auto seen = [&](ushort r, ushort j) RELATIVE_INLINE {
      vec<bool, Run> result;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const uint token = token_start + x + Stride * j + i;
        result[i] = token - place[r].first <= place[r].position - place[r].first;
        if constexpr (Tree)
          if (part.tree && token >= part.origin)
            result[i] = token - part.origin < 32u && ((place[r].ancestors >> (token - part.origin)) & 1u);
      }
      return result;
    };
    const auto value_scales = [&](ushort j) RELATIVE_INLINE {
      if constexpr (Quantized) return *reinterpret_cast<device const Few *>(tensors.value_scales + x + Stride * j);
      else return Few(1.0f);
    };
    if constexpr (General) {
      if (raise) {
        // From the raised row's largest weight of the step.
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          float largest = -INFINITY;
#pragma unroll
          for (ushort j = 0; j < Runs; ++j) {
            const Few own_scale = log2(max(value_scales(j), Few(SplashChunkLeastValueScale)));
            const Few of = select(Few(-INFINITY), score[r * Runs + j] + own_scale, seen(r, j));
#pragma unroll
            for (ushort i = 0; i < Run; ++i) largest = max(largest, of[i]);
          }
          largest = matmul_row_max(largest);
          if (x == 0) scratch.reduced[slot * M + scored_row(r)] = largest - SplashChunkHead;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (ushort q = 0; q < HeldRows; ++q) {
          const ushort row = y + 8 * q;
          const float before = reference[q];
          if ((raised >> row) & 1u)
#pragma unroll
            for (ushort p = 0; p < Pages; ++p) reference[q] = max(reference[q], scratch.reduced[p * M + row]);
          const float rescale = reference[q] == before ? 1.0f
                                : before == -INFINITY  ? 0.0f
                                                       : fast::exp2(before - reference[q]);
          if (q / OwnRows == band) sums[q % OwnRows] *= rescale;
#pragma unroll
          for (ushort j = 0; j < Runs; ++j)
#pragma unroll
            for (ushort i = 0; i < Run; ++i) running[Lanes::element(q, j, Runs) + i] *= rescale;
        }
        if (sg == 0 && lane == 0) atomic_store_explicit(&scratch.raised, 0u, memory_order_relaxed);
      }
    }
    // The largest value scale counts only tokens the row sees, so that no token past its end moves its bits.
    float added[OwnRows], largest_scale[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      added[r] = 0.0f;
      largest_scale[r] = Quantized ? SplashChunkLeastValueScale : 1.0f;
    }
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      const Few values = value_scales(j);
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        Few weight = fast::exp2(score[r * Runs + j] - reference[band * OwnRows + r]);
        FewHalf weighted = FewHalf(weight * values);
        vec<bool, Run> visible = true;
        if constexpr (General) {
          visible = seen(r, j);
          weight = select(Few(0.0f), weight, visible);
          // Clear unseen weights by their bits: their scales may hold a NaN, and fast math may take 0 x NaN for 0.
          weighted = as_type<FewHalf>(select(vec<ushort, Run>(0), as_type<vec<ushort, Run>>(weighted), visible));
        }
#pragma unroll
        for (ushort i = 0; i < Run; ++i) {
          added[r] += weight[i];
          if constexpr (Quantized) largest_scale[r] = max(largest_scale[r], visible[i] ? values[i] : 0.0f);
        }
        *reinterpret_cast<threadgroup FewHalf *>(own + (y + 8 * r) * Span + Stride * j + x) = weighted;
      }
    }
    if (!raise)
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r)
        if (added[r] * largest_scale[r] >= SplashChunkMostWeight)
          atomic_fetch_or_explicit(&scratch.raised, 1u << scored_row(r), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise) {
      raised = atomic_load_explicit(&scratch.raised, memory_order_relaxed);
      if (raised) return false;
    }
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) sums[r] += added[r];
#pragma unroll
    for (ushort p = 0; p < Pages; ++p) {
      if (General && first + p >= page_end) break;
      auto weights = page_weights(scratch.weights + p * M * Span);
      const ValueOperand plane =
          splash_kv_operand<ValueLevels>(addressing.page(page_table[first + p]).values, levels_of(p));
      auto values = value_columns(plane + sg * 32 * N);
      pv.run(weights, values, running);
    }
    // A barrier must follow the products before the lanes go on, into the finish too.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
  };

  const SplashAttentionWholePages whole = splash_attention_whole_pages<Window>(
      least, part.end() - least, Tree && part.tree, part.origin);
  // The first page with a key within the extent of the part's least position.
  const uint biased_from = splash_attention_first_page<SPLASH_RELATIVE_ATTENTION_EXTENT - 1>(least);
  const uint plain_begin = max(whole.begin, page_begin), plain_end = min(whole.end, page_end);
  bool raise = !splits.resumes;
  for (uint first = page_begin; first < page_end;) {
    const bool plain = !raise && first >= plain_begin && first + Pages <= plain_end;
    bool stepped;
    if (!plain) stepped = step(first, raise, true_type(), true_type());
    else if (Window != 0 || first + Pages > biased_from) stepped = step(first, false, false_type(), true_type());
    else stepped = step(first, false, false_type(), false_type());
    raise = !stepped;
    if (stepped) first += Pages;
    opening = false;
  }
  finish(running, sums, reference);
}

// Where a part's finish writes the out-projection's input, and with writes_table that input's Table16 and sums.
struct RelativeAttentionOutput {
  device const bfloat *projection;
  device bfloat *hidden;
  device bfloat *table;
  device float *sums;
  ulong packed;
  bool writes_table;
};

// The last split to arrive combines all of them with the sink, one more key with no value. A row whose sums are not
// finite writes zeros. A part that pauses only saves its state. Rotated turns the rows back before they are rounded.
template <ushort M, ushort Pages, class Lanes, bool Rotated, class Running, class Scratch>
RELATIVE_INLINE inline void relative_attention_finish(thread Running &running, thread const float *sums,
                                                      thread const float *references, RelativeAttentionPart part,
                                                      uint kv_head, RelativeAttentionSplits splits,
                                                      RelativeAttentionOutput output, threadgroup Scratch &scratch,
                                                      ushort lane, ushort sg) {
  using Row = RelativeAttentionRow;
  constexpr ushort D = SplashRelativeHeadDim, HeldRows = M / 8;
  constexpr ushort Bands = SplashRelativeSimdgroups / Pages, OwnRows = HeldRows / Bands;
  constexpr ushort Run = Lanes::Run, Stride = Lanes::Stride, Runs = 32 / Stride;
  constexpr uint Width = SplashRelativeQueryHeads * D;
  using Few = vec<float, Run>;
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, thread_index = sg * 32 + lane;
  const bool split = splits.count > 1, keeps = split || splits.pauses;
  const uint kept_rows = splits.pauses ? M : part.active;
  // Run j of the lane's row r of the running output, and where its split keeps it.
  const auto held = [&](ushort r, ushort j) RELATIVE_INLINE {
    Few few;
#pragma unroll
    for (ushort i = 0; i < Run; ++i) few[i] = running[Lanes::element(r, j, Runs) + i];
    return few;
  };
  const auto kept = [&](uint of, ushort r, ushort j) RELATIVE_INLINE {
    return reinterpret_cast<device coherent(device) Few *>(
        splits.partials + (ulong(of) * Scratch::Rows + y + 8 * r) * D + sg * 32 + x + Stride * j);
  };
  const auto statistic = [&](uint of, uint row) RELATIVE_INLINE {
    return splits.statistics + (ulong(of) * Scratch::Rows + row) * 2;
  };
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) {
    const float sum = matmul_row_sum(sums[r]);
    if (x == 0) scratch.reduced[sg / Bands * M + y + 8 * (sg % Bands * OwnRows + r)] = sum;
  }
#pragma unroll
  for (ushort q = 0; q < HeldRows; ++q) {
    if (sg == 0 && x == 0) scratch.references[y + 8 * q] = references[q];
    if (keeps && y + 8u * q < kept_rows)
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) *kept(splits.split, q, j) = held(q, j);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < kept_rows) {
    float sum = 0.0f;
#pragma unroll
    for (ushort p = 0; p < Pages; ++p) sum += scratch.reduced[p * M + thread_index];
    scratch.totals[thread_index] = sum;
    if (keeps) {
      device coherent(device) float *own = statistic(splits.split, thread_index);
      own[0] = scratch.references[thread_index];
      own[1] = sum;
    }
  }
  if (splits.pauses) return;
  if (split && !split_arrive_last(splits.counter, splits.count, thread_index, &scratch.arrival)) return;
  // All splits' statistics at once, not one thread per row waiting for each split. The weights, queries and scales are
  // free by now and hold them.
  threadgroup float *weights = reinterpret_cast<threadgroup float *>(scratch.weights),
                    *split_sums = reinterpret_cast<threadgroup float *>(scratch.queries),
                    *denominators = scratch.scales;
  static_assert(sizeof(scratch.weights) >= M * SPLASH_RELATIVE_ATTENTION_SPLITS * sizeof(float) &&
                    sizeof(scratch.queries) >= M * SPLASH_RELATIVE_ATTENTION_SPLITS * sizeof(float),
                "the rows' splits lie in memory the steps are done with");
  if (split) {
    for (uint i = thread_index; i < part.active * splits.count; i += SplashRelativeSimdgroups * 32) {
      const float2 of = *reinterpret_cast<device const coherent(device) float2 *>(
          statistic(i % splits.count, i / splits.count));
      weights[i] = of.x;
      split_sums[i] = of.y;
    }
  } else if (thread_index < part.active) {
    weights[thread_index] = scratch.references[thread_index];
    split_sums[thread_index] = scratch.totals[thread_index];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < part.active) {
    const uint fused = part.first + thread_index, row = fused / SplashRelativeGroup;
    const uint head = kv_head * SplashRelativeGroup + fused % SplashRelativeGroup;
    const float sink =
        float(output.projection[(output.packed + row) * Row::Stride + Row::SinkOffset + head]) * SplashLog2E;
    threadgroup float *own = weights + thread_index * splits.count;
    float reference = sink;
    for (uint of = 0; of < splits.count; ++of) reference = max(reference, own[of]);
    float denominator = 0.0f;
    for (uint of = 0; of < splits.count; ++of) {
      own[of] = fast::exp2(own[of] - reference);
      denominator += own[of] * split_sums[thread_index * splits.count + of];
    }
    denominators[thread_index] = denominator + fast::exp2(sink - reference);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Few numerators[HeldRows * Runs];
#pragma unroll
  for (ushort q = 0; q < HeldRows * Runs; ++q) numerators[q] = 0.0f;
  for (uint of = 0; of < splits.count; ++of)
#pragma unroll
    for (ushort r = 0; r < HeldRows; ++r) {
      const uint row = y + 8u * r;
      const bool live = row < part.active;
      const float weight = live ? weights[row * splits.count + of] : 0.0f;
#pragma unroll
      for (ushort j = 0; j < Runs; ++j)
        numerators[r * Runs + j] +=
            weight * (of == splits.split ? held(r, j) : live ? Few(*kept(of, r, j)) : Few(0.0f));
    }
  if constexpr (Rotated) {
    // A simdgroup a row, Batch rows at a time through the queries' memory; the numerators then hold the quotients.
    constexpr ushort Batch = sizeof(scratch.queries) / (D * sizeof(float));
    static_assert(Batch % 8 == 0, "a batch holds whole rows of every lane");
    threadgroup float *rows = reinterpret_cast<threadgroup float *>(scratch.queries);
#pragma unroll
    for (ushort from = 0; from < M; from += Batch) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort r = 0; r < HeldRows; ++r) {
        const ushort row = y + 8 * r;
        if (row < from || row >= from + Batch) continue;
        const float denominator = denominators[row];
#pragma unroll
        for (ushort j = 0; j < Runs; ++j)
          *reinterpret_cast<threadgroup Few *>(rows + (row - from) * D + sg * 32 + x + Stride * j) =
              denominator > 0.0f ? numerators[r * Runs + j] / denominator : Few(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (ushort row = sg; row < Batch; row += SplashRelativeSimdgroups) {
        threadgroup float4 *own = reinterpret_cast<threadgroup float4 *>(rows + row * D) + lane;
        const float4 read = *own;
        float turned[4] = {read.x, read.y, read.z, read.w};
        splash_kv_simd_unrotate<D, true>(turned, lane);
        *own = float4(turned[0], turned[1], turned[2], turned[3]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort r = 0; r < HeldRows; ++r) {
        const ushort row = y + 8 * r;
        if (row < from || row >= from + Batch) continue;
#pragma unroll
        for (ushort j = 0; j < Runs; ++j)
          numerators[r * Runs + j] =
              *reinterpret_cast<threadgroup const Few *>(rows + (row - from) * D + sg * 32 + x + Stride * j);
      }
    }
  }
#pragma unroll
  for (ushort r = 0; r < HeldRows; ++r) {
    const uint row = y + 8u * r;
    if (row >= part.active) continue;
    const uint fused = part.first + row;
    const ulong packed = output.packed + fused / SplashRelativeGroup;
    const uint head = kv_head * SplashRelativeGroup + fused % SplashRelativeGroup;
    const float denominator = denominators[row];
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      const uint column = head * D + sg * 32 + x + Stride * j;
      const vec<bfloat, Run> gates = *reinterpret_cast<device const vec<bfloat, Run> *>(
          output.projection + packed * Row::Stride + Row::GateOffset + column);
      Few quotient;
      if constexpr (Rotated) quotient = numerators[r * Runs + j];
      else quotient = denominator > 0.0f ? numerators[r * Runs + j] / denominator : Few(0.0f);
      vec<bfloat, Run> value;
#pragma unroll
      for (ushort i = 0; i < Run; ++i)
        value[i] = bfloat(float(bfloat(quotient[i])) * splash_sigmoid(float(gates[i])));
      *reinterpret_cast<device vec<bfloat, Run> *>(output.hidden + packed * Width + column) = value;
    }
  }
  if (output.writes_table) {
    // The device barrier makes the rows this threadgroup just wrote readable.
    threadgroup_barrier(mem_flags::mem_device);
    for (uint row = sg; row < part.active; row += SplashRelativeSimdgroups) {
      const uint fused = part.first + row;
      const ulong packed = output.packed + fused / SplashRelativeGroup;
      const uint first = (kv_head * SplashRelativeGroup + fused % SplashRelativeGroup) * D;
      device const bfloat *written = output.hidden + packed * Width + first;
#pragma unroll
      for (uint span = 0; span < D / 64; ++span)
        gguf_sg::Table16::write(output.table + packed / 8 * Width * 8,
                                output.sums + packed / 8 * gguf_sg::Table16::sums_per_tile(Width), Width,
                                first / 64 + span, packed % 8, lane, written[64 * span + 2 * lane],
                                written[64 * span + 2 * lane + 1]);
    }
  }
  if (split) split_release(splits.counter, thread_index);
}

template <uint Window>
inline SplashRelativeAttentionRun relative_attention_run(RelativeAttentionPart part, uint splits, uint split, uint pass,
                                                         uint pass_pages, uint passes) {
  return splash_relative_attention_run(splash_attention_first_page<Window>(part.least()),
                                       splash_attention_pages(part.end()), splits, split, pass, pass_pages, passes);
}

// In fp32, as in the source model.
inline float relative_attention_log_scale(uint position) {
  return 1.0f + SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA *
                    precise::log(max(float(position + 1) / SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR, 1.0f));
}

// M fused rows, a row a simdgroup: scaled, clipped and rounded to bf16 as the source model does, queries also to INT8
// codes where the scratch holds those. Rows past the part's get scale 0 and score nothing.
template <ushort M, bool Rotated, class Scratch>
RELATIVE_INLINE inline void relative_attention_stage(device const bfloat *projection, ulong packed,
                                                     device const float *query_scale,
                                                     device const float *relative_scale, bool position_scaled,
                                                     RelativeAttentionPart part, uint kv_head,
                                                     threadgroup Scratch &scratch, ushort lane, ushort sg) {
  using Row = RelativeAttentionRow;
  using QueryElement = typename Scratch::QueryElement;
  constexpr ushort D = SplashRelativeHeadDim, States = Row::States;
  constexpr float ScoreScale = splash_attention_scale<SplashRelativeHeadDim>() * SplashLog2E;
  constexpr ushort Own = M / SplashRelativeSimdgroups, Batch = 2;
  for (ushort from = 0; from < Own; from += Batch) {
    float4 query[Batch], state[Batch];
    float log_scale[Batch];
#pragma unroll
    for (ushort i = 0; i < Batch; ++i) {
      const uint fused = part.first + min(uint(sg + (from + i) * SplashRelativeSimdgroups), part.active - 1);
      const uint row = fused / SplashRelativeGroup;
      const uint head = kv_head * SplashRelativeGroup + fused % SplashRelativeGroup;
      device const bfloat4 *source =
          reinterpret_cast<device const bfloat4 *>(projection + (packed + row) * Row::Stride);
      query[i] = float4(source[head * (D / 4) + lane]) *
                 reinterpret_cast<device const float4 *>(query_scale)[head * (D / 4) + lane];
      state[i] = lane < States / 4
                     ? float4(source[Row::StateOffset / 4 + head * (States / 4) + lane]) *
                           reinterpret_cast<device const float4 *>(relative_scale)[head * (States / 4) + lane]
                     : float4(0.0f);
      log_scale[i] = position_scaled
                         ? relative_attention_log_scale(part.origin + (part.tree ? uint(part.tree[row].depth) : row))
                         : 1.0f;
    }
#pragma unroll
    for (ushort i = 0; i < Batch; ++i) {
      const ushort row = sg + (from + i) * SplashRelativeSimdgroups;
      const float2 squares = simd_sum(float2(dot(query[i], query[i]), dot(state[i], state[i])));
      bfloat4 rounded = bfloat4(query[i] * relative_attention_clip(squares.x, SPLASH_RELATIVE_ATTENTION_QK_CLIP));
      bfloat4 clipped = bfloat4(state[i] * relative_attention_clip(squares.y, SPLASH_RELATIVE_ATTENTION_STATE_CLIP));
      if (position_scaled) {
        rounded = bfloat4(float4(rounded) * log_scale[i]);
        clipped = bfloat4(float4(clipped) * log_scale[i]);
      }
      if constexpr (Rotated) {
        const float4 read = float4(rounded);
        float turned[4] = {read.x, read.y, read.z, read.w};
        splash_kv_simd_rotate<D, true>(turned, lane);
        rounded = bfloat4(float4(turned[0], turned[1], turned[2], turned[3]));
      }
      if (lane < States / 4) reinterpret_cast<threadgroup bfloat4 *>(scratch.states + row * States)[lane] = clipped;
      float scale = ScoreScale;
      if constexpr (is_same_v<QueryElement, int8_t>) {
        const float4 size = abs(float4(rounded));
        const Int8Block block = int8_activation_block(simd_max(max(max(size.x, size.y), max(size.z, size.w))));
        reinterpret_cast<threadgroup char4 *>(scratch.queries + row * D)[lane] =
            char4(int8_activation_code(float4(rounded), block.inverse));
        scale *= as_type<float>(int8_activation_bits(block.scale, simd_all(!int8_activation_not_finite(rounded))));
      } else {
        reinterpret_cast<threadgroup bfloat4 *>(scratch.queries + row * D)[lane] = rounded;
      }
      if (lane == 0) scratch.scales[row] = row < part.active ? scale : 0.0f;
    }
  }
}
