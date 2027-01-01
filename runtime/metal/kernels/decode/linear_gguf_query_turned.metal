// DeepSeek-V4.1's second query matrix and the rotary turn of its outputs in one dispatch (ops::Linear::
// addProjectionTurned): the bits of gguf_matrix_a_m16 (linear_gguf_matrix.metal) and then latent_query_rotate
// (kernels/shared/latent_rotation.metal) over what it stored, on the matrix's own grid.
//
// Up to a finished sum this is gguf_matrix::project of one fragment, word for word: the chains along K, their fold in
// simdgroup order, and in a split plan the partials, which the last partition to arrive adds in partition order. New is
// what becomes of a sum. Every threadgroup rounds it to bf16 and stores it, as before. A threadgroup whose columns are
// among those a head turns first turns the rounded value. It asks for its rows' positions and its pairs' frequencies as
// soon as its K loop is over, before its simdgroups meet; the loop itself knows nothing of them.
#pragma clang fp reassociate(off)
#include "metal/abi/GgufQueryTurned.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_query_turned {

// A threadgroup's memory and the outputs a thread folds, those of gguf_matrix.
struct Shared {
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][GGUF_FRAGMENT_ROWS][GGUF_COLUMN_COLUMNS];
  uint arrival;
};
constant constexpr uint kOutputs = GGUF_FRAGMENT_ROWS * GGUF_COLUMN_COLUMNS / GGUF_COLUMN_THREADS;
// Thread t folds the elements t and t + GGUF_COLUMN_THREADS of the 16 x 32: simdgroup s the rows s and s + kRowStep,
// each lane the column of its number, so that the two values of a pair are in lanes 2 j and 2 j + 1.
constant constexpr uint kRowStep = GGUF_COLUMN_THREADS / GGUF_COLUMN_COLUMNS;
static_assert(GGUF_COLUMN_COLUMNS == 32 && kOutputs == 2, "a simdgroup folds two rows of its threadgroup's columns");

// What latent_query_rotate makes of `stored`, a lane's value of a pair as the matrix has rounded it, in the words of
// that kernel, which is compiled with Metal's default math but for contract(off). There `stored` comes back from
// memory. Here it never leaves the registers, and the XOR with `zero`, a parameter that is 0, keeps a compiler from
// going on with the sum from before the rounding. The sine is asked for first because LLVM orders a sum's terms by it:
// so the odd value's two products stand in the order they have in that kernel once compiled, and a back end that made
// one of them part of an fma after all would take the same one.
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

} // namespace gguf_query_turned

// Grid (columns / GGUF_COLUMN_COLUMNS, K partitions), GGUF_COLUMN_THREADS threads, at most GGUF_FRAGMENT_ROWS rows.
// Bindings: the matrix's (input, planes, output, partials and counters), the rows' positions, the pairs' frequencies;
// then GgufQueryTurnedParams.
kernel void gguf_matrix_query_turned_m16(
    device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
    device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],
    device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
    device const uint *positions [[buffer(7)]], device const float *frequencies [[buffer(8)]],
    constant GgufQueryTurnedParams &turn [[buffer(9)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace gguf_query_turned;
  threadgroup Shared shared;
  const GgufColumnParams p = turn.matrix;
  const uint tile = group.x, split = group.y;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  // Whether the threadgroup's columns turn, all at their head's end, and what an output needs for it.
  const uint head_column = destination0 % turn.width, first_turned = turn.width - 2 * turn.pairs;
  const bool turns = head_column >= first_turned;
  const auto position_of = [&](uint row) { return turns && row < p.rows ? positions[row] : 0u; };
  const auto lane_frequency = [&]() { return turns ? frequencies[(head_column - first_turned + lane) / 2] : 0.0f; };
  const auto store = [&](uint row, uint column, float total, uint row_position, float frequency)
                         __attribute__((always_inline)) {
    const bfloat stored = gguf_epilogue<EpNone, bfloat>(total, input, at(row, column));
    output[at(row, column)] = turns ? turned(stored, row_position, frequency, lane, turn.zero) : stored;
  };
  float own[kOutputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums<F, GGUF_FRAGMENT_ROWS>(
        input, K, w0, w1, meta, column0, begin + sg, end, GGUF_COLUMN_SPLITS, shared.table, ushort(lane),
        [&](ushort, auto elements) __attribute__((always_inline)) {
          // On their way while the simdgroups meet.
          const uint2 row_positions = uint2(position_of(sg), position_of(sg + kRowStep));
          const float frequency = lane_frequency();
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < p.rows) shared.parts[sg][row][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                       column = index % GGUF_COLUMN_COLUMNS;
            if (row >= p.rows) continue;
            float total = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
            own[o] = total;
            if (p.splits > 1) partials[partial(split, row, column)] = total;
            else store(row, column, total, row_positions[o], frequency);
          }
        });
  });
  if (p.splits == 1) return;
  // One counter per 32 destination columns.
  device atomic_uint *counter = counters + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (uint o = 0; o < kOutputs; ++o) {
    const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
               column = index % GGUF_COLUMN_COLUMNS;
    if (row >= p.rows) continue;
    float total[1];
    split_sums(total, p.splits, 1, [&](uint s, uint) { return partials[partial(s, row, column)]; });
    store(row, column, total[0], position_of(row), lane_frequency());
  }
  split_release(counter, tid);
}

// The same for the one live row of a decode step of DeepSeek-V4.1, 1280 inputs to 64 heads of 512 columns in one K
// partition, with these numbers in the code (ops::Linear::addProjectionTurned): nothing waits for parameters before the
// first weights are asked for. Its chains, their fold and the turn are the kernel's above; the zero comes from memory
// with the position. Bindings: input, planes, output, the row's position, the pairs' frequencies, and a record of zeros
// (metal/abi/FixedShapes.h), of which each simdgroup reads its copy.
kernel void gguf_matrix_query_turned_fixed(
    device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
    device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]], device const uint *positions [[buffer(5)]],
    device const float *frequencies [[buffer(6)]], device const uint4 *zeros [[buffer(7)]],
    uint tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace gguf_query_turned;
  constexpr uint K = 1280, kHead = 512, kFirstTurned = kHead - 2 * 32;
  threadgroup Shared shared;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, head_column = column0 % kHead;
  const bool turns = head_column >= kFirstTurned;
  fused_formats()(kFusedFormat0, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, sg * 32 + lane, GGUF_COLUMN_THREADS);
    matrix_sums<F, GGUF_FRAGMENT_ROWS>(
        input, K, w0, w1, meta, column0, sg, K / 32, GGUF_COLUMN_SPLITS, shared.table, ushort(lane),
        [&](ushort, auto elements) __attribute__((always_inline)) {
          // On their way while the simdgroups meet.
          const uint position = turns && sg == 0 ? positions[0] : 0u, zero = turns ? zeros[2 * sg].x : 0u;
          const float frequency = turns ? frequencies[(head_column - kFirstTurned + lane) / 2] : 0.0f;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row == 0) shared.parts[sg][0][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg != 0) return;
          float total = 0.0f;
          for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][0][lane];
          const bfloat stored = gguf_epilogue<EpNone, bfloat>(total, input, ulong(column0 + lane));
          output[column0 + lane] = turns ? turned(stored, position, frequency, lane, zero) : stored;
        });
  });
}
