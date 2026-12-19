#pragma clang fp reassociate(off)
#include "metal/kernels/common/kv_path_commit.h"
#include "metal/kernels/common/relative_attention_part.h"
#include "metal/kernels/common/relative_attention_store.h"

// Relative attention (ops::RelativeAttention): a prompt chunk's store of its
// K/V, then its rows' attention; a decode step's attention, which stores its
// lanes' own; and the commit of a step's accepted paths. The geometry is
// Inkling-2-Mini's: 24 query heads over 8 KV heads of 128 dimensions. Each is
// compiled for INT8 and BF16 pages and the rotated formats' (kv_paging.h
// SPLASH_KV_ROTATED_FORMATS), whose parts rotate their queries, read 4-bit
// codes expanded to int8 levels and turn their rows back from the values'
// rotation before they round them (relative_attention_part.h).

// Bindings: the convolved K and V rows, the command's layout, the parameters
// and its page tables (splash_attention_page_table). StagedCodes: the bytes
// an INT8 page's codes stage in (RelativeAttentionStored::StagedBytes), a word
// where BF16 and the rotated formats' pages stage none.
#define RELATIVE_ATTENTION_STORE(Name, CacheElement, StagedCodes)                                              \
  kernel void Name(device const bfloat *keys [[buffer(0)]], device const bfloat *values [[buffer(1)]],        \
                   device const SplashLaneRows *layout [[buffer(2)]],                                         \
                   constant SplashAttentionParams &params [[buffer(3)]],                                      \
                   constant ulong *page_tables [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],   \
                   uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                      \
    alignas(4) threadgroup int8_t staged[StagedCodes];                                                        \
    relative_attention_store_phase<SplashRelativeKvHeads, CacheElement>(                                      \
        keys, values, splash_attention_page_table(page_tables, params, group.z), layout, params, staged, group, \
        thread_index, lane, simd_group);                                                                      \
  }
RELATIVE_ATTENTION_STORE(relative_attention_q8_store, int8_t, RelativeAttentionStored::StagedBytes)
RELATIVE_ATTENTION_STORE(relative_attention_bf16_store, bfloat, 4)
#define RELATIVE_ATTENTION_ROTATED_STORE(Format, CacheElement, ...)                                            \
  RELATIVE_ATTENTION_STORE(relative_attention_##Format##_store, CacheElement, 4)
SPLASH_KV_ROTATED_FORMATS(RELATIVE_ATTENTION_ROTATED_STORE)
#undef RELATIVE_ATTENTION_ROTATED_STORE
#undef RELATIVE_ATTENTION_STORE

// The attention: threadgroup splash_relative_attention_place's of a dispatch's
// sequences, a split of a part of one KV head. It stages its part's queries
// and states, reads its pages and ends its part (relative_attention_part.h).
// Each part runs in the first of Forms that holds its rows, so that a lane's
// few rows cost no more beside a wider lane's.
//
// For a decode step's lanes of one part a KV head it first stores, plainly,
// the K/V of the lane's rows that lie on its pages. No other threadgroup of
// the dispatch reads those slots, so nothing is handed over: the lane's part
// is the only one of its KV head that reads the lane's pages (lanes of more
// parts have theirs stored by a dispatch before,
// ops::RelativeAttentionPlan::storesApart), a page is in one split's run alone,
// by which the rows are taken here too (splash_relative_attention_run and
// _stores, which execution_plans_test.cc walks), and the page is no other
// lane's: lanes share whole pages of an earlier command's, which no command
// writes (Cache::publishCommittedBlocks). Its own threads load them past
// relative_attention_pages' device barrier.
template <bool Decode, uint Window, typename CacheElement, class Lanes, class Scratch, class... Forms>
inline void relative_attention_phase(
    device const bfloat *projection, device const bfloat *keys, device const bfloat *values,
    device const float *query_scale, device const float *relative_scale, device bfloat *table,
    device coherent(device) float *partials, device coherent(device) float *statistics, device atomic_uint *counters,
    device bfloat *hidden, device bfloat *out_table, device float *out_sums, device const SplashTreeRow *tree,
    device const SplashLaneRows *layout, constant SplashRelativeAttentionParams &relative, constant ulong *page_tables,
    threadgroup Scratch &scratch, uint group, ushort lane, ushort sg) {
  constexpr ushort D = SplashRelativeHeadDim;
  constexpr uint MostRows = SPLASH_RELATIVE_ATTENTION_PART_ROWS, SlotValues = MostRows * D;
  constant SplashAttentionParams &params = relative.attention;
  const uint s = splash_attention_sequence_of_tile(params, group / SplashRelativeKvHeads);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashRelativeAttentionPlace place = splash_relative_attention_place(
      group - sequence.first_slot, SPLASH_RELATIVE_ATTENTION_PARTS(sequence.row_bound), sequence.split_count);
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint fused = rows.rows * SplashRelativeGroup, first = place.part * MostRows;
  // A part's merge holds SPLASH_RELATIVE_ATTENTION_SPLITS splits, fewer than
  // the paged attention's contract allows.
  if (!splash_attention_contract_valid(params, sequence) || sequence.split_count > SPLASH_RELATIVE_ATTENTION_SPLITS ||
      place.kv_head >= SplashRelativeKvHeads || first >= fused)
    return;
  const RelativeAttentionPart part{sequence.committed_tokens, first, min(MostRows, fused - first),
                                   Decode && params.trees ? tree + rows.first : nullptr};
  const SplashRelativeAttentionRun run =
      relative_attention_run<Window>(part, sequence.split_count, place.split, relative.pass, relative.pass_pages,
                                     relative.passes[s]);
  if (run.begin >= run.end) return;
  // The part's slots, its splits' partials, which the last of them to finish
  // reads (split_reduce.h): no pointer but these coherent ones reaches them.
  const uint index = place.kv_head * SPLASH_RELATIVE_ATTENTION_PARTS(sequence.row_bound) + place.part;
  const ulong slot = ulong(sequence.first_slot) + ulong(index) * sequence.split_count;
  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);
  if (Decode && SPLASH_RELATIVE_ATTENTION_PARTS(sequence.row_bound) == 1)
    for (uint row = sg; row < rows.rows; row += SplashRelativeSimdgroups) {
      const uint at = sequence.committed_tokens + row, page = at / SplashKvPageTokens;
      if (splash_relative_attention_stores(run, page))
        relative_attention_store_head<SplashRelativeKvHeads, CacheElement>(
            keys, values, (ulong(rows.first) + row) * (SplashRelativeKvHeads * D) + place.kv_head * D,
            page_table[page], params.kv, place.kv_head, at % SplashKvPageTokens, lane);
    }
  const auto attend = [&](auto form) RELATIVE_INLINE {
    using Form = decltype(form);
    relative_attention_stage<Form::Rows, SplashKvPlanes<CacheElement>::Rotated>(
        projection, rows.first, query_scale, relative_scale, Window == 0, part, place.kv_head, scratch, lane, sg);
    const RelativeAttentionSplits splits{partials + slot * SlotValues, statistics + slot * MostRows * 2,
                                         counters + sequence.first_slot + index, place.split, run.written,
                                         !Decode && run.resumes, !Decode && run.pauses};
    relative_attention_pages<Form::Rows, Form::Pages, Window, Decode, Lanes, CacheElement>(
        table, relative.low_table != 0, page_table, params.kv, place.kv_head, part, run.begin, run.end, splits, scratch,
        lane, sg, [&](thread auto &running, thread const float *sums, thread const float *references) RELATIVE_INLINE {
          relative_attention_finish<Form::Rows, Form::Pages, Lanes, SplashKvPlanes<CacheElement>::Rotated>(
              running, sums, references, part, place.kv_head, splits,
              {projection, hidden, out_table, out_sums, rows.first, relative.writes_table != 0}, scratch, lane, sg);
        });
  };
  bool attended = false;
  ((attended = attended || (part.active <= Forms::Rows && (attend(Forms()), true))), ...);
}

// The most rows of a step's pages, of one page after another, that any of
// Forms takes.
template <class... Forms> constexpr ushort relative_attention_page_rows() {
  ushort most = 0;
  ((most = Forms::Rows * Forms::Pages > most ? Forms::Rows * Forms::Pages : most), ...);
  return most;
}
// The most pages a step of any of Forms takes.
template <class... Forms> constexpr ushort relative_attention_most_pages() {
  ushort most = 0;
  ((most = Forms::Pages > most ? Forms::Pages : most), ...);
  return most;
}
// The fewest pages a step of any of Forms takes.
template <class... Forms> constexpr ushort relative_attention_step_pages() {
  ushort fewest = 0xffff;
  ((fewest = Forms::Pages < fewest ? Forms::Pages : fewest), ...);
  return fewest;
}

// Bindings: the projection rows, the convolved K and V rows and the learned
// scales of the queries and states, the bias table
// (SPLASH_RELATIVE_ATTENTION_TABLE_ROWS), the workspace's partials, statistics
// and counters (zero before and after), the out-projection's input rows, its
// table and the table's sums (other buffers of the dispatch without a table),
// the command's tree rows (another buffer of the dispatch without), its
// layout, the parameters and its page tables.
#define RELATIVE_ATTENTION(Name, Decode, Window, CacheElement, QueryElement, Lanes, ...)                      \
  kernel void Name(device const bfloat *projection [[buffer(0)]], device const bfloat *keys [[buffer(1)]],    \
                   device const bfloat *values [[buffer(2)]], device const float *query_scale [[buffer(3)]],  \
                   device const float *relative_scale [[buffer(4)]], device bfloat *table [[buffer(5)]],      \
                   device coherent(device) float *partials [[buffer(6)]],                                      \
                   device coherent(device) float *statistics [[buffer(7)]],                                    \
                   device atomic_uint *counters [[buffer(8)]], device bfloat *hidden [[buffer(9)]],           \
                   device bfloat *out_table [[buffer(10)]], device float *out_sums [[buffer(11)]],            \
                   device const SplashTreeRow *tree [[buffer(12)]],                                           \
                   device const SplashLaneRows *layout [[buffer(13)]],                                        \
                   constant SplashRelativeAttentionParams &params [[buffer(14)]],                             \
                   constant ulong *page_tables [[buffer(15)]], uint group [[threadgroup_position_in_grid]],   \
                   ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    using Scratch = RelativeAttentionScratchOf<CacheElement, relative_attention_page_rows<__VA_ARGS__>(),       \
                                               QueryElement, relative_attention_most_pages<__VA_ARGS__>()>;   \
    threadgroup Scratch scratch;                                                                              \
    relative_attention_phase<Decode, Window, CacheElement, Lanes, Scratch, __VA_ARGS__>(                      \
        projection, keys, values, query_scale, relative_scale, table, partials, statistics, counters, hidden, \
        out_table, out_sums, tree, layout, params, page_tables, scratch, group, lane, sg);                    \
  }
// For a full layer's whole history, its queries and states position-scaled,
// and, _w1023, a sliding layer's window, unscaled; for prompt chunks and,
// _lanes, for decode steps; INT8 pages with bf16 or INT8 queries and BF16
// pages, in the lane layout of Apple10 and Apple11; and in Apple9's (_pairs),
// whose GPUs score no INT8 queries. Each layout's forms are those that took
// the least time on its GPUs. The rotated formats' pages take bf16 queries in
// either layout: rot8's the forms of INT8's, and a format with a plane of
// 4-bit codes (rot-k8v4, rot4) forms of two pages a step, whose plane tile
// (RelativeAttentionPlaneScratch) fits threadgroup memory beside the rest.
#define RELATIVE_QUAD_FORMS RelativeAttentionForm<8, 4>, RelativeAttentionForm<16, 2>, RelativeAttentionForm<32, 2>
#define RELATIVE_PAIR_FORMS \
  RelativeAttentionForm<8, 4>, RelativeAttentionForm<16, 4>, RelativeAttentionForm<24, 4>, RelativeAttentionForm<32, 2>
#define RELATIVE_PLANE_FORMS RelativeAttentionForm<16, 2>, RelativeAttentionForm<32, 2>
static_assert(relative_attention_step_pages<RELATIVE_QUAD_FORMS>() == SPLASH_RELATIVE_ATTENTION_STEP_PAGES &&
                  relative_attention_step_pages<RELATIVE_PAIR_FORMS>() == SPLASH_RELATIVE_ATTENTION_STEP_PAGES &&
                  relative_attention_step_pages<RELATIVE_PLANE_FORMS>() == SPLASH_RELATIVE_ATTENTION_STEP_PAGES,
              "a plan counts a step's pages as the fewest any form takes");
// A rotated format's forms in a layout, by whether it has a plane of 4-bit
// codes.
#define RELATIVE_ROTATED_FORMS_SplashKvR8(Layout) RELATIVE_##Layout##_FORMS
#define RELATIVE_ROTATED_FORMS_SplashKvRK8V4(Layout) RELATIVE_PLANE_FORMS
#define RELATIVE_ROTATED_FORMS_SplashKvR4(Layout) RELATIVE_PLANE_FORMS
#define RELATIVE_ATTENTION_ROTATED(Format, CacheElement, Suffix, Decode, Window)                              \
  RELATIVE_ATTENTION(relative_attention_##Format##Suffix, Decode, Window, CacheElement, bfloat, MatmulLaneQuads, \
                     RELATIVE_ROTATED_FORMS_##CacheElement(QUAD))                                             \
  RELATIVE_ATTENTION(relative_attention_##Format##_pairs##Suffix, Decode, Window, CacheElement, bfloat,       \
                     MatmulLanePairs, RELATIVE_ROTATED_FORMS_##CacheElement(PAIR))
#define RELATIVE_ATTENTION_FORMATS(Suffix, Decode, Window)                                                    \
  RELATIVE_ATTENTION(relative_attention_q8##Suffix, Decode, Window, int8_t, bfloat, MatmulLaneQuads,          \
                     RELATIVE_QUAD_FORMS)                                                                     \
  RELATIVE_ATTENTION(relative_attention_q8q##Suffix, Decode, Window, int8_t, int8_t, MatmulLaneQuads,         \
                     RELATIVE_QUAD_FORMS)                                                                     \
  RELATIVE_ATTENTION(relative_attention_bf16##Suffix, Decode, Window, bfloat, bfloat, MatmulLaneQuads,        \
                     RELATIVE_QUAD_FORMS)                                                                     \
  RELATIVE_ATTENTION(relative_attention_q8_pairs##Suffix, Decode, Window, int8_t, bfloat, MatmulLanePairs,    \
                     RELATIVE_PAIR_FORMS)                                                                     \
  RELATIVE_ATTENTION(relative_attention_bf16_pairs##Suffix, Decode, Window, bfloat, bfloat, MatmulLanePairs,  \
                     RELATIVE_PAIR_FORMS)                                                                     \
  SPLASH_KV_ROTATED_FORMATS(RELATIVE_ATTENTION_ROTATED, Suffix, Decode, Window)
RELATIVE_ATTENTION_FORMATS(, false, 0)
RELATIVE_ATTENTION_FORMATS(_w1023, false, 1023)
RELATIVE_ATTENTION_FORMATS(_lanes, true, 0)
RELATIVE_ATTENTION_FORMATS(_lanes_w1023, true, 1023)
#undef RELATIVE_ATTENTION_FORMATS
#undef RELATIVE_ATTENTION_ROTATED
#undef RELATIVE_ROTATED_FORMS_SplashKvR4
#undef RELATIVE_ROTATED_FORMS_SplashKvRK8V4
#undef RELATIVE_ROTATED_FORMS_SplashKvR8
#undef RELATIVE_PLANE_FORMS
#undef RELATIVE_PAIR_FORMS
#undef RELATIVE_QUAD_FORMS
#undef RELATIVE_ATTENTION

// The path commit (kernels/common/kv_path_commit.h) of the pages relative
// attention stores: its KV heads, values dimension-major
// (ops::RelativeAttention::addPathCommit).
PAGED_ATTENTION_PATH_COMMIT(relative_attention_q8_commit, SplashRelativeKvHeads, SplashRelativeHeadDim, int8_t, false)
PAGED_ATTENTION_PATH_COMMIT(relative_attention_bf16_commit, SplashRelativeKvHeads, SplashRelativeHeadDim, bfloat, false)
#define RELATIVE_ATTENTION_ROTATED_COMMIT(Format, CacheElement, ...)                                           \
  PAGED_ATTENTION_PATH_COMMIT(relative_attention_##Format##_commit, SplashRelativeKvHeads, SplashRelativeHeadDim, \
                              CacheElement, false)
SPLASH_KV_ROTATED_FORMATS(RELATIVE_ATTENTION_ROTATED_COMMIT)
#undef RELATIVE_ATTENTION_ROTATED_COMMIT
#undef PAGED_ATTENTION_PATH_COMMIT
