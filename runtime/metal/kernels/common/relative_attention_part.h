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

// Relative attention (metal/abi/RelativeAttention.h) of a part: up to
// SPLASH_RELATIVE_ATTENTION_PART_ROWS fused rows of one KV head, a row of each
// of its three query heads after another, over a run of the pages they see.
// Its four simdgroups, one per 32 dimensions of a head, each run matmul2d on
// shapes the accelerator multiplies near its rate. A step takes two or four
// pages: each simdgroup scores its share of a page's rows, all or half of
// them, adds the distance biases, takes the softmax in registers, the lanes'
// elements of the product as they lie, and leaves the weights in threadgroup
// memory, from which every simdgroup then adds all the step's pages to its
// dimensions of the running output: three barriers a step (four where it
// raises a reference), where a loop that cooperates on every page takes three
// a page.
//
// A page's biases are a product too: the rows' relative states by the bias
// table's rows of the distances from the page's tokens to the rows, which
// span SplashRelativeSpan of them, the table's rows descending in distance
// (SPLASH_RELATIVE_ATTENTION_TABLE_PAD), so that a row's biases of a page are
// 32 consecutive columns of its own, at its position's shift. They pass
// through the step's weights' memory, read before the weights take their
// place.
//
// A row's weights are 2^(score - reference), FP16. Its reference sets the
// largest weight of the part's first step, its value scale counted in, at
// 2^SplashChunkHead (chunk_softmax.h); a later weight may pass that until
// SplashChunkMostWeight, within FP16's range, where the row alone takes a
// reference from the step's largest and rescales what it holds. So a row's
// bits follow its own scores, whatever rows share its part.
//
// A rotated format (kv_paging.h SplashKvPlanes) is read as the paged
// attention reads it: queries rotated as the store rotates the keys, 4-bit
// codes expanded to int8 levels in threadgroup memory (kv_packed.h, the
// part's plane tile, RelativeAttentionPlaneScratch), and each output row
// rotated back from the values' rotation before it is rounded
// (kv_rotation.h).
//
// A row's biases reach its scores through FP16 (kept), each off by at most
// half an FP16 unit: a weight is off by a factor of at most e^(1/256) where
// its bias lies between 8 and 16, and e^(1/128) between 16 and 32.
// Inkling-2-Mini's biases stay within 16, its bias table's rows of norms at
// most 2.0 and its states clipped to 8; a full layer's position scale grows
// its states past 8K tokens, by 1.35 at 256K and 1.49 at the KV ceiling's 1M,
// and its biases past 16 with them, to 24 at most.

constant constexpr ushort SplashRelativeGroup = SPLASH_RELATIVE_ATTENTION_GROUP;
constant constexpr ushort SplashRelativeKvHeads = SPLASH_RELATIVE_ATTENTION_KV_HEADS;
constant constexpr ushort SplashRelativeHeadDim = SPLASH_RELATIVE_ATTENTION_HEAD_DIM;
constant constexpr ushort SplashRelativeQueryHeads = SPLASH_RELATIVE_ATTENTION_QUERY_HEADS;
// A part's simdgroups, 32 of a head's dimensions each.
constant constexpr ushort SplashRelativeSimdgroups = SplashRelativeHeadDim / 32;
// The distances a page's product takes, and those of the last of its tokens
// short of the part's least position: a part's positions lie within 16 and a
// page's tokens within 32.
constant constexpr ushort SplashRelativeSpan = 48, SplashRelativeSlack = 15;
static_assert(SPLASH_TARGET_VERIFY_ROWS - 1 <= SplashRelativeSlack, "a tree's depths lie within the slack");
static_assert(SPLASH_RELATIVE_ATTENTION_PART_ROWS / SPLASH_RELATIVE_ATTENTION_GROUP + 1 <= SplashRelativeSlack,
              "a chain part's positions lie within the slack");
static_assert(SplashRelativeSpan == SplashKvPageTokens + SplashRelativeSlack + 1,
              "a page's product takes its tokens' distances and the slack's");
static_assert(SPLASH_RELATIVE_ATTENTION_TABLE_PAD >= SplashRelativeSpan,
              "a page's product that starts past the table's top reads its zeros alone");

#define RELATIVE_INLINE __attribute__((always_inline))

// A projection row of relative attention, a row each of the command's packed
// rows (ops::RelativeAttentionRows), its blocks where
// metal/abi/RelativeAttention.h lays them out, its rows Stride apart.
struct RelativeAttentionRow {
  static constexpr constant uint States = SPLASH_RELATIVE_ATTENTION_STATES;
  static constexpr constant uint GateOffset = SPLASH_RELATIVE_ATTENTION_GATE_OFFSET;
  static constexpr constant uint StateOffset = SPLASH_RELATIVE_ATTENTION_STATE_OFFSET;
  static constexpr constant uint SinkOffset = SPLASH_RELATIVE_ATTENTION_SINK_OFFSET;
  static constexpr constant uint Stride = SPLASH_RELATIVE_ATTENTION_PROJECTION_STRIDE;
};

// A form a part runs in: products of Rows fused rows, its own and what rows
// they lack, in steps of Pages pages.
template <ushort M, ushort StepPages> struct RelativeAttentionForm {
  static constexpr constant ushort Rows = M, Pages = StepPages;
};

// A part's threadgroup memory, of forms whose steps take at most PageRows rows
// of a page: its rows' queries, bf16 or their INT8 codes, and relative states,
// which every step's products read (staged here and not in the part's slot of
// the workspace, which one threadgroup hands another); the step's weights
// [page][row][token], rows SplashRelativeSpan apart as their biases before
// them are; each row's score scale, reference and sum; a value a (page, row)
// for the rows' reductions over the simdgroups; the rows whose reference a
// step raises, a bit each; and the arrival of split_arrive_last.
// (A macro, as Metal takes no derived classes: the plane scratch below holds
// the same fields first.)
#define RELATIVE_ATTENTION_SCRATCH_FIELDS(PageRows, Query)                                                          \
  static constexpr constant ushort Rows = SPLASH_RELATIVE_ATTENTION_PART_ROWS;                                      \
  using QueryElement = Query;                                                                                       \
  static_assert(Rows <= 32, "the raised rows are a word's bits");                                                   \
  alignas(16) Query queries[Rows * SplashRelativeHeadDim];                                                          \
  alignas(16) bfloat states[Rows * SPLASH_RELATIVE_ATTENTION_STATES];                                               \
  alignas(16) half weights[PageRows * SplashRelativeSpan];                                                          \
  float scales[Rows];                                                                                               \
  float references[Rows];                                                                                           \
  float totals[Rows];                                                                                               \
  float reduced[PageRows];                                                                                          \
  atomic_uint raised;                                                                                               \
  uint arrival;
template <ushort PageRows, typename Query> struct RelativeAttentionScratch {
  RELATIVE_ATTENTION_SCRATCH_FIELDS(PageRows, Query)
};
// A part's of a rotated format with a plane of 4-bit codes: the scratch above,
// and the int8 levels of a step's Pages pages of one plane at a time, which
// its steps expand them into (relative_attention_pages): a page's keys
// [token][dimension], or its values [dimension][token].
template <ushort PageRows, typename Query, ushort Pages> struct RelativeAttentionPlaneScratch {
  RELATIVE_ATTENTION_SCRATCH_FIELDS(PageRows, Query)
  static constexpr constant uint PlaneBytes = SplashKvPageTokens * SplashRelativeHeadDim;
  alignas(16) int8_t planes[Pages * PlaneBytes];
};
#undef RELATIVE_ATTENTION_SCRATCH_FIELDS
// The scratch a kernel of CacheElement's pages takes, of forms whose steps
// take at most PageRows rows and Pages pages.
template <typename CacheElement, ushort PageRows, typename Query, ushort Pages>
using RelativeAttentionScratchOf =
    conditional_t<splash_kv_grouped<CacheElement, false>() || splash_kv_grouped<CacheElement, true>(),
                  RelativeAttentionPlaneScratch<PageRows, Query, Pages>, RelativeAttentionScratch<PageRows, Query>>;

// A part's rows: fused rows `first` to first + active - 1 of a sequence whose
// row 0 is at `origin`, a chain, or with `tree` (its rows' places) a block of
// which every row sits at its own slot from origin on and attends its path.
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
// What a lane keeps of each of the rows it scores: the first key its window
// sees, its position, and in a tree its path.
struct RelativeAttentionRowPlace {
  uint first;
  uint position;
  uint ancestors;
};

// Where a part's splits leave what each makes of its pages, partials
// [split][fused row][dimension] and statistics [split][fused row][reference,
// sum], Scratch::Rows rows a split, for the one that arrives last
// (split_reduce.h) to combine. `count` of the splits hold pages; a part of one
// leaves nothing. A part that reads its history in passes, alone, leaves its
// state there where a later pass takes it up (pauses), and took it from there
// where an earlier one left it (resumes).
struct RelativeAttentionSplits {
  device coherent(device) float *partials;
  device coherent(device) float *statistics;
  device atomic_uint *counter;
  uint split;
  uint count;
  bool resumes;
  bool pauses;
};

// The running output and sums of a part over its pages [page_begin, page_end),
// from what relative_attention_stage staged, the bias table, with `low` its
// second plane's rows behind the first's
// (SPLASH_RELATIVE_ATTENTION_TABLE_ROWS), and the sequence's page table, whose
// slots of the part's own rows are stored. A step takes Pages pages: the
// simdgroups share their M rows out, as many rows of a page each.
// Then finish(running, sums, reference): the lanes' elements of
// matmul2d(M, 32, 32)'s destination, M fused rows by the simdgroup's 32
// dimensions, each lane's part of the sums of the rows it scored, and the
// references of those it holds, in powers of two. With splits.resumes it
// starts from the state an earlier pass left. Tree compiles the masks and
// distances of a block.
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
  // The rows of a lane's: those it holds of the running output, y + 8 q, and
  // of them those it scores, from its simdgroup's band's on.
  constexpr ushort HeldRows = M / 8, OwnRows = Scored / 8;
  static_assert(Scored * Bands == M && OwnRows * 8 == Scored, "the simdgroups share a step's rows out evenly");
  static_assert(Bands * Pages == SplashRelativeSimdgroups, "the simdgroups share a step's pages out evenly");
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  using Planes = SplashKvPlanes<CacheElement>;
  // A rotated format's planes of 4-bit codes reach the products as int8
  // levels in the scratch's plane tile; every other plane in place.
  constexpr bool PackedKeys = splash_kv_grouped<CacheElement, false>();
  constexpr bool PackedValues = splash_kv_grouped<CacheElement, true>();
  using KeyPointer = conditional_t<PackedKeys, threadgroup int8_t *, device typename Planes::Key *>;
  using ValuePointer = conditional_t<PackedValues, threadgroup int8_t *, device typename Planes::Value *>;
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
  const auto key_tokens = [](KeyPointer keys) RELATIVE_INLINE {
    return tensor(keys, extents<int, D, N>(), array<int, 2>{1, D});
  };
  const auto table_rows = [](device bfloat *from) RELATIVE_INLINE {
    return tensor(from, extents<int, S, Span>(), array<int, 2>{1, S});
  };
  const auto page_weights = [](threadgroup half *weights) RELATIVE_INLINE {
    return tensor(weights, extents<int, N, M>(), array<int, 2>{1, Span});
  };
  const auto value_columns = [](ValuePointer values) RELATIVE_INLINE {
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
    // A row's sum goes to one of the lanes that add it up.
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
  // The rows the step before flagged: their weights passed the limit. Every
  // row's, before the first.
  uint raised = ~0u;
  bool opening = true;
  // The staged rows, and a decode step's K/V of its own rows, which threads of
  // this threadgroup stored on the pages that they all load from here on.
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  const SplashKvAddressing<SplashRelativeKvHeads, D, CacheElement> addressing(kv, kv_head);
  // One step, the pages from `first` on, and whether it added them: one of
  // whose weights passed the limit adds none, and runs again with `raise`. A
  // plain step takes whole pages, each held and seen by every row, and raises
  // nothing; one without biases pages past every row's extent.
  const auto step = [&](uint first, bool raise, auto general, auto biased) RELATIVE_INLINE {
    constexpr bool General = decltype(general)::value, Biased = decltype(biased)::value;
    const uint page = first + slot, token_start = page * N;
    const bool held = !General || page < page_end;
    // A plane of 4-bit codes: the step's pages' keys, or its values where
    // its keys are read in place, expanded into the plane tile, which the
    // step before's value product, past its last barrier, is done with.
    if constexpr (PackedKeys || PackedValues) {
#pragma unroll
      for (ushort p = 0; p < Pages; ++p) {
        if (General && first + p >= page_end) break;
        const SplashKvPageTensors<CacheElement> expanded = addressing.page(page_table[first + p]);
        threadgroup char *tile = reinterpret_cast<threadgroup char *>(scratch.planes + p * Scratch::PlaneBytes);
        if constexpr (PackedKeys)
          splash_kv_packed_expand_keys<D, Planes::KeyBits>(expanded.keys, tile, sg * 32 + lane);
        else
          splash_kv_packed_expand_values<D>(expanded.values, tile, sg * 32 + lane);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    SplashKvPageTensors<CacheElement> tensors{};
    // The distance of the page's first column of biases, in a tree at least
    // that of the longest path, whose own tokens count back along it.
    const int top = max(int(least) - int(token_start), 0) + SplashRelativeSlack;
    threadgroup half *own = scratch.weights + (slot * M + band * Scored) * Span;
    auto scores = qk.template get_destination_cooperative_tensor<decltype(query_rows), decltype(key_tokens(nullptr)),
                                                                 Score>();
    half kept[Lanes::elements(OwnRows, SpanRuns)];
    if (held) {
      tensors = addressing.page(page_table[page]);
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
      KeyPointer key_plane;
      if constexpr (PackedKeys) key_plane = scratch.planes + slot * Scratch::PlaneBytes;
      else key_plane = tensors.keys;
      auto keys = key_tokens(key_plane);
      qk.run(query_rows, keys, scores);
    }
    // The language needs no barrier here: the barrier after the step before's
    // value product orders its reads of the weights before these writes. It
    // stays for macOS 26.5's driver, which miscomputed a step whose products
    // read threadgroup memory (the queries and states above) and whose lanes
    // then wrote other threadgroup memory (`own`) with no barrier between:
    // do not remove it without that driver's stress. The first
    // step of a General part, after the staging's barrier, runs without it,
    // as that stress found safe.
    if (!General || !opening || (PackedKeys && PackedValues)) threadgroup_barrier(mem_flags::mem_threadgroup);
    // Both planes of 4-bit codes: the step's values take the keys' place in
    // the plane tile, past the barrier above, by which every simdgroup's key
    // product is done, and before the barrier ahead of the value products.
    if constexpr (PackedKeys && PackedValues) {
#pragma unroll
      for (ushort p = 0; p < Pages; ++p) {
        if (General && first + p >= page_end) break;
        splash_kv_packed_expand_values<D>(addressing.page(page_table[first + p]).values,
                                          reinterpret_cast<threadgroup char *>(scratch.planes + p * Scratch::PlaneBytes),
                                          sg * 32 + lane);
      }
    }
    // Run j of the lane's scores of its row r, biased, in powers of two.
    Few score[OwnRows * Runs];
    if (held) {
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
              // A plain step's page lies wholly before the part's least
              // position (splash_attention_whole_pages) and its rows within
              // the slack past it (the asserts by SplashRelativeSpan): its
              // columns lie in [0, Span) unclamped.
              const int column = General ? clamp(top - distance, 0, int(Span) - 1) : top - distance;
              added[i] = float(own[(y + 8 * r) * Span + column]);
            }
            added *= SplashLog2E;
          }
          score[r * Runs + j] = fma(raw, keys * scratch.scales[scored_row(r)], added);
        }
      }
      if constexpr (Biased) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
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
        // A reference for each row that takes one, from the step's largest
        // weight of it.
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          float largest = -INFINITY;
          if (held)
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
    // A row's weights summed, and the largest value scale among the tokens it
    // sees: all of a plain step's, and of a general one's its own, so that no
    // token past its end moves its bits.
    float added[OwnRows], largest_scale[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      added[r] = 0.0f;
      largest_scale[r] = Quantized ? 0.0f : 1.0f;
    }
    if (held) {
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
            // A token a row does not see weighs nothing whatever its scales
            // hold, a NaN of a request before too: by its bits, as fast math
            // may take 0 x NaN for 0.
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
    }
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
      ValuePointer value_plane;
      if constexpr (PackedValues) value_plane = scratch.planes + p * Scratch::PlaneBytes;
      else value_plane = addressing.page(page_table[first + p]).values;
      auto values = value_columns(value_plane + sg * 32 * N);
      pv.run(weights, values, running);
    }
    // As the chunk's step (splash_attention_chunk_split): past the products a
    // barrier, before the lanes go on, the finish too.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
  };

  const SplashAttentionWholePages whole = splash_attention_whole_pages<Window>(
      least, part.end() - least, Tree && part.tree, part.origin);
  // The first page a key of which lies within the extent of the part's least
  // position.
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

// Where a part's finish writes: a sequence's rows of the out-projection's
// input, from its first packed row `packed`, and with writes_table that
// input's Table16 and its sums; and its rows of the projection, whose gates
// and sinks its output takes.
struct RelativeAttentionOutput {
  device const bfloat *projection;
  device bfloat *hidden;
  device bfloat *table;
  device float *sums;
  ulong packed;
  bool writes_table;
};

// Ends a split of a part: its rows' sums over its lanes, then, where it alone
// holds pages or has arrived last, each row's output: the splits' partials,
// weighed by their references against the row's own, over their sums and the
// sink's, one more key with no value; rounded to bf16, times the sigmoid of
// its query head's gate, and rounded again. A row whose sums are not finite
// writes zeros. A part that a later pass takes up leaves its state, of every
// row of its form, and ends there. A rotated format's rows (Rotated) are
// turned back from the values' rotation (splash_kv_simd_unrotate) before they
// are rounded, a batch of rows at a time through the queries' memory, which
// the steps are done with.
template <ushort M, ushort Pages, class Lanes, bool Rotated = false, class Running, class Scratch>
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
  // Each row's splits' references and sums, one after another, which all the
  // threads load at once, where a thread a row waited on each of its splits in
  // turn; then each split's weight in its reference's place, and the rows'
  // denominators in their score scales'.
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
    // Each row's quotients, [row][dimension] in fp32 for Batch rows at a
    // time, turned back a simdgroup a row, a lane four neighbouring
    // dimensions (splash_kv_simd_unrotate's packed form); the numerators
    // take them back in their place.
    constexpr ushort Batch = sizeof(scratch.queries) / (D * sizeof(float));
    static_assert(Batch % 8 == 0, "a batch holds whole rows of every lane");
    threadgroup float *rows = reinterpret_cast<threadgroup float *>(scratch.queries);
#pragma unroll
    for (ushort from = 0; from < M; from += Batch) {
      // The rows' splits' sums (in the queries' memory), and the batch before,
      // are read.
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
    // The rows this threadgroup wrote, read back past a device barrier, into
    // the out-projection's table, a simdgroup a row, a span of 64 of its
    // dimensions at a time, two a lane.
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

// The pages a split of a part reads (splash_relative_attention_run) of those
// the part's rows see.
template <uint Window>
inline SplashRelativeAttentionRun relative_attention_run(RelativeAttentionPart part, uint splits, uint split, uint pass,
                                                         uint pass_pages, uint passes) {
  return splash_relative_attention_run(splash_attention_first_page<Window>(part.least()),
                                       splash_attention_pages(part.end()), splits, split, pass, pass_pages, passes);
}

// A position-scaled layer's factor of a row at `position`, in fp32 as the
// source's.
inline float relative_attention_log_scale(uint position) {
  return 1.0f + SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA *
                    precise::log(max(float(position + 1) / SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR, 1.0f));
}

// Stages M fused rows of a part, a row a simdgroup: each query, scaled by
// query_scale ([query head][dimension]), clipped and rounded to bf16 as the
// source's projection returns it, and with position_scaled scaled again by its
// row's log scale and rounded, into `queries`, or its INT8 codes by the
// int8-activation rule (int8_activations.h), or Rotated, a rotated format's,
// rotated as the store rotates the keys (splash_kv_simd_rotate, a lane four
// neighbouring dimensions) and rounded again; its relative states, scaled by
// relative_scale ([query head][state]), clipped and scaled alike, into
// `states`; and its scores' scale, in powers of two, into scratch.scales. A
// row past the part's scores nothing, whatever its slot holds. A simdgroup
// issues the loads of two rows before it waits on either.
template <ushort M, bool Rotated = false, class Scratch>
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
