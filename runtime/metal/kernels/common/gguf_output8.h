#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/split_reduce.h"

// The frame of the kernels that run the eight first output matrices of DeepSeek-V4.1's attention, 4096 inputs to 1024
// outputs each in Q5_K, in one dispatch of a decode step (ops::Linear::addGroupedOutputFold), with the bits of
// gguf_matrix_output8_m16 (kernels/decode/linear_gguf_matrix.metal) in four K partitions.
//
// What is added to what, in fp32. A K partition holds 32 of a matrix's 128 groups of 32 inputs. Its chain s of eight
// adds the products of its groups s, s + 8, s + 16 and s + 24 onto 0 (matrix_sums, kernels/common/gguf_matrix_tile.h).
// The partition adds its chains' sums onto 0 in their order, the output the partitions' onto 0 in theirs, and the total
// rounds to bf16. gguf_matrix_output8_m16 runs a threadgroup a partition: 1,024 of them, whose sums meet in device
// memory behind two fences and a counter each. Its plan is one matrix's (ops::Linear's), whose 32 column tiles are too
// few to keep the memory busy whole. The eight matrices are 256.
//
// So here a threadgroup takes a whole column tile. Its simdgroup s walks chain s of one partition after the other, the
// sums from 0 in each, and leaves the live rows' in threadgroup memory. There the threadgroup folds them in the order
// above. A tile is four times a partition's work, and tiles that do not go into the cores evenly make some cores work
// on while the others wait. So the first tiles of the grid are whole, as many as every core gets the same number of,
// and each of the rest is four threadgroups of a partition, whose sums meet as other matrices' do (split_reduce.h).
//
// Includers set `#pragma clang fp reassociate(off)` first.
namespace gguf_output8 {

typedef FmtQ5K F;

// The dispatch's matrices, a matrix's K partitions and a partition's chains.
constant constexpr uint kMatrices = 8, kPartitions = 4, kChains = GGUF_COLUMN_SPLITS;

struct Planes {
  device uchar *w0, *w1, *meta;
};

// A threadgroup's memory: the chains' sums of the 32 columns, a slot for each live row of a partition, and a split
// tile's arrival.
template <ushort Slots> struct Shared {
  float sums[Slots][kChains][GGUF_COLUMN_COLUMNS];
  uint arrival;
};

// The live rows of a kernel for one, or for up to Rows.
template <ushort Rows> inline uint live_rows(uint rows) { return Rows == 1 ? 1u : min(rows, uint(Rows)); }

// A threadgroup's work: the K partitions [first, last) of column tile `tile` of the joined outputs.
struct Place {
  uint tile, first, last;
};
// In a grid of W + kPartitions (tiles - W) threadgroups, the first W take a tile each and the others a partition of
// those after them.
inline Place place(uint group, uint grid, uint tiles) {
  const uint whole = (kPartitions * tiles - grid) / (kPartitions - 1);
  if (group < whole) return {group, 0, kPartitions};
  const uint rest = group - whole, partition = rest % kPartitions;
  return {whole + rest / kPartitions, partition, partition + 1};
}

// The sum of row `sg` and column `lane` of the tile over the partitions [first, last): for each, walk(partition, park)
// runs this simdgroup's chains and hands every sum to park(chain, row, column, sum). `live` rows, no more than Slots
// and the simdgroups are; as many partitions as the slots hold are folded together.
template <ushort Slots, class Walk>
inline float fold(uint live, uint first, uint last, uint sg, uint lane, threadgroup Shared<Slots> &shared, Walk walk) {
  const uint together = min(uint(kPartitions), uint(Slots) / live);
  float total = 0.0f;
  for (uint partition = first; partition < last; ++partition) {
    const uint slot = (partition - first) % together;
    walk(partition, [&](uint chain, uint row, uint column, float sum) __attribute__((always_inline)) {
      if (row < live) shared.sums[slot * live + row][chain][column] = sum;
    });
    if (slot + 1 < together && partition + 1 < last) continue;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < live) {
      for (uint b = 0; b <= slot; ++b) {
        float part = 0.0f;
        for (uint s = 0; s < kChains; ++s) part += shared.sums[b * live + sg][s][lane];
        total += part;
      }
    }
    // The next partitions' sums overwrite those just read.
    if (partition + 1 < last) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return total;
}

// Stores the tile's outputs from fold's sums. A split tile's partitions meet first, as gguf_matrix::project's do: the
// partials are [partition][live row][joined column], and a tile's counter is zero before and after.
template <ushort Slots>
inline void store(float own, uint live, Place at, device bfloat *output, device coherent(device) float *partials,
                  device atomic_uint *counters, uint out_stride, uint sg, uint lane,
                  threadgroup Shared<Slots> &shared) {
  const uint column = at.tile * GGUF_COLUMN_COLUMNS + lane, tid = sg * 32 + lane;
  if (at.last - at.first == kPartitions) {
    if (sg < live) output[ulong(sg) * out_stride + column] = bfloat(own);
    return;
  }
  const auto partial = [&](uint s) { return (ulong(s) * live + sg) * out_stride + column; };
  if (sg < live) partials[partial(at.first)] = own;
  if (!split_arrive_last(counters + at.tile, kPartitions, tid, &shared.arrival)) return;
  if (sg < live) {
    float total[1];
    split_sums(total, uint(kPartitions), 1, [&](uint s, uint) { return partials[partial(s)]; });
    output[ulong(sg) * out_stride + column] = bfloat(total[0]);
  }
  split_release(counters + at.tile, tid);
}

} // namespace gguf_output8

// Bindings of every kernel: the inputs of all matrices, sixteen rows of 8 K values; the joined outputs; the matrices'
// planes (w0, w1, meta), matrix after matrix; the split tiles' partials and counters; GgufColumnParams at four splits,
// but for a kernel that has them in its code. Grid W + 4 (tiles - W) (gguf_output8::place).
#define GGUF_OUTPUT8_BUFFERS                                                                                   \
  device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],                               \
      device uchar *a0 [[buffer(2)]], device uchar *b0 [[buffer(3)]], device uchar *m0 [[buffer(4)]],          \
      device uchar *a1 [[buffer(5)]], device uchar *b1 [[buffer(6)]], device uchar *m1 [[buffer(7)]],          \
      device uchar *a2 [[buffer(8)]], device uchar *b2 [[buffer(9)]], device uchar *m2 [[buffer(10)]],         \
      device uchar *a3 [[buffer(11)]], device uchar *b3 [[buffer(12)]], device uchar *m3 [[buffer(13)]],       \
      device uchar *a4 [[buffer(14)]], device uchar *b4 [[buffer(15)]], device uchar *m4 [[buffer(16)]],       \
      device uchar *a5 [[buffer(17)]], device uchar *b5 [[buffer(18)]], device uchar *m5 [[buffer(19)]],       \
      device uchar *a6 [[buffer(20)]], device uchar *b6 [[buffer(21)]], device uchar *m6 [[buffer(22)]],       \
      device uchar *a7 [[buffer(23)]], device uchar *b7 [[buffer(24)]], device uchar *m7 [[buffer(25)]],       \
      device coherent(device) float *partials [[buffer(26)]], device atomic_uint *counters [[buffer(27)]]
#define GGUF_OUTPUT8_ARGS                                                                                      \
  GGUF_OUTPUT8_BUFFERS, constant GgufColumnParams &p [[buffer(28)]],                                           \
      uint group [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]],                        \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
#define GGUF_OUTPUT8_PLANES(index)                                                                             \
  gguf_output8::Planes planes;                                                                                 \
  switch (index) {                                                                                             \
    case 0: planes = {a0, b0, m0}; break;                                                                      \
    case 1: planes = {a1, b1, m1}; break;                                                                      \
    case 2: planes = {a2, b2, m2}; break;                                                                      \
    case 3: planes = {a3, b3, m3}; break;                                                                      \
    case 4: planes = {a4, b4, m4}; break;                                                                      \
    case 5: planes = {a5, b5, m5}; break;                                                                      \
    case 6: planes = {a6, b6, m6}; break;                                                                      \
    case 7: planes = {a7, b7, m7}; break;                                                                      \
    default: return;                                                                                           \
  }
