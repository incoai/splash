// A decode step's indexer from its scores to its key lists beside the second query matrix of its layer, which reads and
// writes nothing of the indexer's (metal/abi/LatentIndexLists.h): the first threadgroups are those of
// latent_index_lists, which wait for their keys and for each other's scores more than they compute; the others are
// gguf_matrix_a_m16's of the matrix (kernels/decode/linear_gguf_matrix.metal), which fill the GPU meanwhile. The
// matrix's threadgroups also turn the values latent_query_rotate would turn in place after them.
//
// The scores keep Metal's default math mode, the matrix its own, so that this order of lines matters.
#include "metal/kernels/common/latent_index_lists.h"

#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"

namespace latent_matrix {

// A threadgroup's memory as the matrix has it (gguf_matrix::Shared). The scores and the selection take their words from
// its sums, one after the other: a threadgroup is of the one kind or the other.
struct Shared {
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][GGUF_FRAGMENT_ROWS][GGUF_COLUMN_COLUMNS];
  uint arrival;
};
constant constexpr uint kWords = GGUF_COLUMN_SPLITS * GGUF_FRAGMENT_ROWS * GGUF_COLUMN_COLUMNS;
static_assert(latent_lists::kDots + latent_lists::kRowWeights + latent_lists::kSpans <= kWords &&
                  2 * latent_lists::kBins + latent_lists::kShares<LATENT_LISTS_THREADS> + latent_lists::kLists <=
                      kWords,
              "the matrix's sums have room for the scores and for the selection");
static_assert(GGUF_COLUMN_THREADS == LATENT_LISTS_THREADS, "both kinds are threadgroups of one size");

// The outputs a thread folds: elements t and t + 256 of the fragment's 16 x 32.
constant constexpr uint kOutputs = GGUF_FRAGMENT_ROWS * GGUF_COLUMN_COLUMNS / GGUF_COLUMN_THREADS;

// What latent_query_rotate (kernels/shared/latent_rotation.metal) makes of `stored`, a lane's value of a pair of a
// query's end as the matrix rounded it; lanes 2 i and 2 i + 1 hold a pair. That kernel has Metal's default math but for
// contract(off), and reads the values back from memory: the XOR with `zero`, which is 0 and which the compiler does not
// know, keeps it from going on with the sum from before the rounding. The sine comes first because LLVM orders the
// sum's terms by it, as it does in that kernel.
inline bfloat turned(bfloat stored, uint row_position, float frequency, uint lane, uint zero) {
#pragma clang fp reassociate(on)
#pragma clang fp contract(off)
  const float own = float(as_type<bfloat>(ushort(as_type<ushort>(stored) ^ zero)));
  const float other = simd_shuffle_xor(own, ushort(1));
  const float position = float(row_position);
  const float angle = position * frequency;
  const float sine = precise::sin(angle), cosine = precise::cos(angle);
  const float even = (lane & 1) ? other : own, odd = (lane & 1) ? own : other;
  return (lane & 1) ? bfloat(even * sine + odd * cosine) : bfloat(even * cosine - odd * sine);
}

// gguf_matrix::project of one fragment and one K partition, into bf16, of tile `tile` of the matrix's columns, of which
// a query's last 2 params.pairs are turned.
inline void project(device const bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                    device bfloat *output, device const float *frequencies, device const uint *positions,
                    constant LatentListsMatrixParams &params, uint tile, uint sg, uint lane,
                    threadgroup Shared &shared) {
  const GgufColumnParams p = params.matrix;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint live = min(p.rows, uint(GGUF_FRAGMENT_ROWS)), zero = params.lists.scores.heads >> 8;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  // Whole tiles turn (ops::LatentIndexLists).
  const uint place = column0 % params.width, still = params.width - 2 * params.pairs;
  const bool turns = place >= still;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums<F, GGUF_FRAGMENT_ROWS>(
        input, K, w0, w1, meta, column0, sg, groups, GGUF_COLUMN_SPLITS, shared.table, ushort(lane),
        [&](ushort, auto elements) __attribute__((always_inline)) {
          // What a turn needs, on its way while the simdgroups meet: the loop over K knows nothing of it.
          const float frequency = turns ? frequencies[(place - still + lane) / 2] : 0.0f;
          uint row_positions[kOutputs];
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint row = (tid + o * GGUF_COLUMN_THREADS) / GGUF_COLUMN_COLUMNS;
            row_positions[o] = turns && row < live ? positions[row] : 0u;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < live) shared.parts[sg][row][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                       column = index % GGUF_COLUMN_COLUMNS;
            if (row >= live) continue;
            float total = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
            bfloat value = gguf_epilogue<EpNone, bfloat>(total, input, at(row, column));
            if (turns) value = turned(value, row_positions[o], frequency, lane, zero);
            output[at(row, column)] = value;
          }
        });
  });
}

} // namespace latent_matrix

// Grid: lists.groups threadgroups of each row's scores, then one a tile of GGUF_COLUMN_COLUMNS of the matrix's columns.
// The buffers are latent_index_lists' and then the matrix's input, planes and output and the frequencies of its turn,
// whose positions are the lists'.
[[max_total_threads_per_threadgroup(LATENT_LISTS_THREADS)]] kernel void latent_index_lists_matrix(
    device const bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
    device const SplashKvPage *pages [[buffer(2)]], device const uint *positions [[buffer(3)]],
    device coherent(device) float *scores [[buffer(4)]], device const uint *limits [[buffer(5)]],
    device const uint *kept [[buffer(6)]], device coherent(device) uint *highest [[buffer(7)]],
    device uint *selected [[buffer(8)]], device uint *indices [[buffer(9)]], device uint *counts [[buffer(10)]],
    device atomic_uint *arrivals [[buffer(11)]], device const bfloat *input [[buffer(12)]],
    device uchar *w0 [[buffer(13)]], device uchar *w1 [[buffer(14)]], device uchar *meta [[buffer(15)]],
    device bfloat *output [[buffer(16)]], device const float *frequencies [[buffer(17)]],
    constant LatentListsMatrixParams &p [[buffer(18)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup latent_matrix::Shared shared;
  const uint rows = p.lists.scores.rows, scoring = rows * p.lists.groups;
  if (group >= scoring) {
    latent_matrix::project(input, w0, w1, meta, output, frequencies, positions, p, group - scoring, sg, lane, shared);
    return;
  }
  using namespace latent_lists;
  threadgroup float *words = &shared.parts[0][0][0];
  threadgroup uint *spans = reinterpret_cast<threadgroup uint *>(words + kDots + kRowWeights);
  threadgroup uint *shares = reinterpret_cast<threadgroup uint *>(words + 2 * kBins);
  score_and_list(q, weights, pages, positions, scores, limits, kept, highest, selected, indices, counts, arrivals,
                 p.lists, group % rows, group / rows, lane, sg, words + kDots, words, spans, spans + kHeads,
                 reinterpret_cast<threadgroup atomic_uint *>(words), shares, shares + kShares<LATENT_LISTS_THREADS>,
                 &shared.arrival);
}
