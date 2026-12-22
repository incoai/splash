// oQh experts (metal/abi/TrellisMoe.h) in a MoE block's expert passes (ops/MoE.cpp addTrellisExperts): the grouping's
// tiles (kernels/shared/moe.metal) as the GGUF passes run them (kernels/common/moe_gguf_expert_tile.h), and the
// combine of their bf16 outputs. A pass rotates its grouped rows in their experts' input signs (moe_trellis_rotate),
// the gate/up pass's from the step's rows; the gate/up and down passes then run the matrix tile's sums
// (trellis_strip_sums, kernels/common/gguf_matrix_tile.h), their weights staged where the device has no matrix tile
// (the `s` instances), which take an expert's only tile of one or two rows on column sums (trellis_strip_columns), or
// on Apple10 and Apple11 a 32-row tile's on strips of 32 columns whose lanes load the rotated rows themselves
// (trellis_wide_walk, the w32 passes), and transform whole output blocks in the threadgroup.
#pragma clang fp reassociate(off)
#include "metal/abi/MoE.h"
#include "metal/abi/TrellisMoe.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/moe_expert_chunk.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/trellis_tile.h"

// Tensor file offsets need not be word aligned.
struct StagedWords {
  device const packed_uchar4 *words;
  uint operator[](uint i) const { return as_type<uint>(uchar4(words[i])); }
};

// One thread reorders one raw oQh tile. The source stripes at most 32
// tiles within a row. Signs and row scales are already in slot order.
kernel void moe_trellis_load(device const uchar *staging [[buffer(0)]], device const uint *slots [[buffer(1)]],
                              device const ulong *sources [[buffer(2)]], constant MoeExpertLoadParams &p [[buffer(3)]],
                              constant ulong *chunks [[buffer(4)]], uint3 pos [[thread_position_in_grid]]) {
  constant MoeExpertLoadProjection &q = p.projections[pos.z];
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[pos.y], pos.z);
  const ulong local = c.local;
  device const ulong *at = sources + (ulong(pos.y) * 3 + pos.z) * 3;
  const auto src = [&](uint plane) {
    return reinterpret_cast<device const packed_uchar4 *>(staging + at[plane]);
  };
  const uint i = pos.x;
  if (i < (q.rows + q.columns) / 32)
    reinterpret_cast<device packed_uchar4 *>(c.w1 + local * q.slot_bytes[1])[i] = src(1)[i];
  if (i < q.rows)
    reinterpret_cast<device packed_uchar4 *>(c.meta + local * q.slot_bytes[2])[i] = src(2)[i];
  const uint width = q.columns / 16;
  if (i >= q.rows / 16 * width) return;
  const uint atStripe = i % width % 32, first = i - atStripe;
  const uint count = min(32u, width - first % width);
  const uint code = q.trellis_code, stride = TRELLIS_TILE_STRIDE;
  auto dst = reinterpret_cast<device uint *>(c.w0 + local * q.slot_bytes[0]);
  trellis_unpack_tile(dst + (i - i % stride) * code + i % stride,
                      StagedWords{src(0) + first * code + 4 * atStripe}, code, 4 * count, stride);
}

// A tile's tensor of projection z (metal/abi/TrellisMoe.h): routed expert `expert`'s in its slot's chunk, or the
// shared expert's planes.
struct TrellisExpertTensor {
  device const uint *tiles;
  device const uint *signs;   // input bits, then output bits
  device const float *scales;
  uint code;
};
inline TrellisExpertTensor trellis_expert(uint expert, uint z, constant MoeTrellisPassParams &p,
                                          device const uint *slots, constant ulong *chunks, device const uchar *tiles,
                                          device const uchar *signs, device const uchar *scales) {
  if (expert >= p.experts)
    return {reinterpret_cast<device const uint *>(tiles), reinterpret_cast<device const uint *>(signs),
            reinterpret_cast<device const float *>(scales), p.shared_code};
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[expert], z);
  const ulong row = ulong(c.local) * p.output_size;
  uint code = p.routed_code;
  ulong word = row / 16 * (p.input_size / 16) * trellis_words(code);
  if (kFusedFormat0 == 0) {
    const TrellisExpertSlot slot = reinterpret_cast<device const TrellisExpertSlot *>(c.w0)[c.local];
    code = slot.code;
    word = slot.wordOffset;
  }
  return {reinterpret_cast<device const uint *>(c.w0) + word,
          reinterpret_cast<device const uint *>(c.w1) + ulong(c.local) * ((p.input_size + p.output_size) / 32),
          reinterpret_cast<device const float *>(c.meta) + row, code};
}

// Each grouped row of the pass's tiles: H (D x) / sqrt(Block) of its input (MoeTrellisRotateParams: its route's row of
// the step, or silu(gate) * up of its gate/up outputs, `input` then holding two rows of `width` a grouped row) in the
// input signs of its tile's expert's projection, into the grouped row of `output` and its block sums
// (trellis_rotate_block). Grid (width / Block, the pass's tiles, tile rows), trellis_rotation_threads(Block) threads.
template <uint Block>
kernel void moe_trellis_rotate(device const bfloat *input [[buffer(0)]],
                               device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]],
                               device const uint *grouped_routes [[buffer(3)]], device const uint *slots [[buffer(4)]],
                               device const uint *shared_signs [[buffer(5)]], device uchar *output [[buffer(6)]],
                               constant MoeTrellisRotateParams &p [[buffer(7)]], constant ulong *chunks [[buffer(8)]],
                               uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if (group.z >= tile.rows || !moe_expert_in_range(p.tiles, tile.expert, p.experts)) return;
  const uint row = tile.first_row + group.z;
  device const uint *signs = shared_signs;
  if (tile.expert < p.experts) {
    const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[tile.expert], p.projection);
    signs = reinterpret_cast<device const uint *>(c.w1) + ulong(c.local) * ((p.width + p.output_size) / 32);
  }
  threadgroup float values[Block];
  threadgroup float partial[trellis_rotation_threads(Block) / 32];
  const uint column = group.x * Block;
  device bfloat *rotated = reinterpret_cast<device bfloat *>(output) + ulong(row) * p.width + column;
  float sum;
  if (p.source == MOE_TRELLIS_GATHER) {
    device const bfloat *x = input + ulong(grouped_routes[row] / p.routes_per_row) * p.width + column;
    sum = trellis_rotate_block<Block, false>([&](uint j) { return float(x[j]); }, signs, column, rotated, rotated, tid,
                                             values, partial);
  } else {
    device const bfloat *gate = input + ulong(row) * 2 * p.width + column, *up = gate + p.width;
    sum = trellis_rotate_block<Block, false>(
        [&](uint j) { return float(bfloat(splash_silu(float(gate[j])) * float(up[j]))); }, signs, column, rotated,
        rotated, tid, values, partial);
  }
  if (tid == 0) reinterpret_cast<device float *>(output + p.sums_offset)[ulong(row) * (p.width / Block) + group.x] = sum;
}
template [[host_name("moe_trellis_rotate_b64")]] kernel void moe_trellis_rotate<64>(
    device const bfloat *, device const MoeTileDescriptor *, device const uint *, device const uint *,
    device const uint *, device const uint *, device uchar *, constant MoeTrellisRotateParams &, constant ulong *, uint3,
    uint);
template [[host_name("moe_trellis_rotate_b128")]] kernel void moe_trellis_rotate<128>(
    device const bfloat *, device const MoeTileDescriptor *, device const uint *, device const uint *,
    device const uint *, device const uint *, device uchar *, constant MoeTrellisRotateParams &, constant ulong *, uint3,
    uint);
template [[host_name("moe_trellis_rotate_b256")]] kernel void moe_trellis_rotate<256>(
    device const bfloat *, device const MoeTileDescriptor *, device const uint *, device const uint *,
    device const uint *, device const uint *, device uchar *, constant MoeTrellisRotateParams &, constant ulong *, uint3,
    uint);
template [[host_name("moe_trellis_rotate_b512")]] kernel void moe_trellis_rotate<512>(
    device const bfloat *, device const MoeTileDescriptor *, device const uint *, device const uint *,
    device const uint *, device const uint *, device uchar *, constant MoeTrellisRotateParams &, constant ulong *, uint3,
    uint);
template [[host_name("moe_trellis_rotate_b1024")]] kernel void moe_trellis_rotate<1024>(
    device const bfloat *, device const MoeTileDescriptor *, device const uint *, device const uint *,
    device const uint *, device const uint *, device uchar *, constant MoeTrellisRotateParams &, constant ulong *, uint3,
    uint);
template [[host_name("moe_trellis_rotate_b2048")]] kernel void moe_trellis_rotate<2048>(
    device const bfloat *, device const MoeTileDescriptor *, device const uint *, device const uint *,
    device const uint *, device const uint *, device uchar *, constant MoeTrellisRotateParams &, constant ulong *, uint3,
    uint);
template [[host_name("moe_trellis_rotate_b4096")]] kernel void moe_trellis_rotate<4096>(
    device const bfloat *, device const MoeTileDescriptor *, device const uint *, device const uint *,
    device const uint *, device const uint *, device uchar *, constant MoeTrellisRotateParams &, constant ulong *, uint3,
    uint);

// An expert pass's threadgroup: its output block's 128 columns as eight 16-column strips (trellis_strip) in Parts K
// parts (moe_trellis_parts). Its memory: the sums of one fragment's rows, [row][K part * 128 + column], and, Staged,
// each simdgroup's stage of a unit's 16 x 64 weights, which the lanes store as half4.
template <uint Parts, bool Staged> struct TrellisPassShared {
  static_assert(!Staged || Parts == 1, "a staged strip is one simdgroup's");
  float sums[GGUF_FRAGMENT_ROWS][Parts * TRELLIS_OUTPUT_BLOCK];
  alignas(half4) half stage[Staged ? TRELLIS_TILE_STRIPS : 1][Staged ? 16 * 64 : 1];
};
static_assert(alignof(TrellisPassShared<1, true>) % alignof(half4) == 0 &&
                  __builtin_offsetof(TrellisPassShared<1, true>, stage) % alignof(half4) == 0,
              "the lanes store half4 into the stage");

// The sums of a pass's tile of at most Rows rows (trellis_strip) over output block `local0` (strip_of(strip) its tensor's
// 16-column strip): strip sg % 8 in K part sg / 8. Each fragment's sums meet in shared memory, and finish(row, sum)
// runs its live rows, row r in simdgroup r % the threadgroup's, sum(j) giving column 32 j + lane of the block summed
// over the parts.
template <ushort Rows, uint Parts, bool Staged, class StripOf, class Finish>
inline void trellis_matrix_pass(device const bfloat *x, uint input_size, uint code, uint live, uint local0,
                                StripOf strip_of, uint sg, uint lane,
                                threadgroup TrellisPassShared<Parts, Staged> &shared, Finish finish) {
  constexpr uint Simdgroups = TRELLIS_TILE_STRIPS * Parts;
  const uint strip = sg % TRELLIS_TILE_STRIPS, part = sg / TRELLIS_TILE_STRIPS;
  trellis_strip<Rows, Staged, false>(
      x, x, input_size, strip_of((local0 + strip * 16) / 16), code, part, input_size / 64, Parts, ushort(lane),
      shared.stage[Staged ? strip : 0], live, [&](ushort fi, auto elements) __attribute__((always_inline)) {
        const uint first = uint(fi) * GGUF_FRAGMENT_ROWS,
                   rows = live > first ? min(live - first, GGUF_FRAGMENT_ROWS) : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
          if (row < rows) shared.sums[row][part * TRELLIS_OUTPUT_BLOCK + strip * 16 + column] = v;
        });
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < rows; r += Simdgroups)
          finish(first + r, [&](uint j) {
            float total = 0.0f;
            for (uint q = 0; q < Parts; ++q) total += shared.sums[r][q * TRELLIS_OUTPUT_BLOCK + j * 32 + lane];
            return total;
          });
      });
}

// A pass's tile of `live` rows on the matmuls of the fragments that hold them, at most TileRows / 16, the last of them of
// 8 rows on the staged passes where it holds the rest. There an expert's only tile of one or two rows, which most of a
// decode step's are, runs column sums (`column`, moe_column_tile): a layer took a quarter less time so than with
// matmuls of 8 (the 35B's shape in T4 and T6, 10-core M4). In registers it keeps the matmul: column sums took twice its
// time, a lane per column, whose lanes reload the rows for each of their columns (35B oQ3h, 16-core M5 Pro).
template <ushort TileRows, uint Parts, bool Staged, class StripOf, class Finish>
inline void trellis_tile_sums(device const bfloat *x, uint input_size, uint code, uint live, bool column, uint local0,
                              StripOf strip_of, uint sg, uint lane,
                              threadgroup TrellisPassShared<Parts, Staged> &shared, Finish finish) {
  constexpr ushort Most = TileRows / GGUF_FRAGMENT_ROWS;
  static_assert(Most <= 2, "a pass's tiles hold 16 or 32 rows");
  if constexpr (Staged) {
    if (column)
      return trellis_matrix_pass<GGUF_COLUMN_ROWS>(x, input_size, code, live, local0, strip_of, sg, lane, shared,
                                                   finish);
    if (live <= 8)
      return trellis_matrix_pass<8>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
    if constexpr (Most == 2)
      if (live > 16 && live <= 24)
        return trellis_matrix_pass<24>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
  }
  const uint fragments = (live + GGUF_FRAGMENT_ROWS - 1) / GGUF_FRAGMENT_ROWS;
  if (Most < 2 || fragments <= 1)
    return trellis_matrix_pass<16>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
  if constexpr (Most == 2)
    trellis_matrix_pass<32>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
}

// A tile of at most 32 live rows on strips of 32 columns (ops::MoeConfig::trellisWide): simdgroup s walks all of K for
// columns 32 s .. of output block `local0`, two 16-column strips, in the GGUF matrix tile's matmuls, 16 rows by 32
// columns by 16 inputs (MatmulLaneQuads), and the lanes load the rotated rows themselves, as the expert matrix tile's
// do (moe_matrix_tile.h): lane (x, y) takes inputs x .. x + 3 of a step in rows y and y + 8 of a fragment, a fragment's
// rows past the live ones the last live row again, and decodes columns y + 8 j (j < 4) at quad x / 4 of a unit's four
// steps at once (trellis_bytes over uint4 words). Every sum leaves the registers into `sums` before finish(row, sum)
// runs the live rows, as trellis_matrix_pass runs them.
constant constexpr uint kTrellisWideStrips = TRELLIS_OUTPUT_BLOCK / 32;
typedef float TrellisWideSums[2 * GGUF_FRAGMENT_ROWS][TRELLIS_OUTPUT_BLOCK];
template <ushort Fragments, class StripOf>
inline void trellis_wide_walk(device const bfloat *x, uint input_size, uint code, uint live, uint local0,
                              StripOf strip_of, uint sg, uint lane, threadgroup TrellisWideSums &sums) {
  constexpr auto descriptor = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, 32, kMatrixStep, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
#define TRELLIS_RIGHT op.template get_right_input_cooperative_tensor<bfloat, half, float>()
  auto r0 = TRELLIS_RIGHT, r1 = TRELLIS_RIGHT, r2 = TRELLIS_RIGHT, r3 = TRELLIS_RIGHT;
#undef TRELLIS_RIGHT
  auto s0 = op.template get_destination_cooperative_tensor<decltype(left), decltype(r0), float>();
  auto s1 = op.template get_destination_cooperative_tensor<decltype(left), decltype(r0), float>();
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    if constexpr (Fragments > 1) fn(ushort(1), s1);
  };
  each([&](ushort, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < 16; ++e) total[e] = 0.0f;
  });
  const ushort2 coord = MatmulLaneQuads::at(ushort(lane));
  device const uint2 *rows[Fragments][2];
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (ushort r = 0; r < 2; ++r)
      rows[fi][r] = reinterpret_cast<device const uint2 *>(
          x + ulong(min(fi * GGUF_FRAGMENT_ROWS + coord.y + 8 * r, live - 1)) * input_size + coord.x);
  const uint words = trellis_words(code), first = (local0 + sg * 32) / 16;
  const half centre = trellis_staged_centre(code);
  for (uint u = 0; u < input_size / 64; ++u) {
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const auto unit = reinterpret_cast<device const uint4 *>(strip_of(first + j / 2) + ulong(u) * 4 * words);
      const uint4 bytes = trellis_bytes(unit, code, coord.y + 8 * (j % 2), coord.x / 4);
      const half4 v0 = trellis_half4(bytes.x, centre), v1 = trellis_half4(bytes.y, centre),
                  v2 = trellis_half4(bytes.z, centre), v3 = trellis_half4(bytes.w, centre);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        r0[4 * j + i] = v0[i];
        r1[4 * j + i] = v1[i];
        r2[4 * j + i] = v2[i];
        r3[4 * j + i] = v3[i];
      }
    }
    each([&](ushort fi, thread auto &total) __attribute__((always_inline)) {
      // Step t of the unit: the lane's four inputs of its two rows, and the other lanes', times `weights`.
      const auto multiply = [&](uint t, thread auto &weights) __attribute__((always_inline)) {
        const uint at = u * 16 + t * 4;
        const bfloat4 a = as_type<bfloat4>(rows[fi][0][at]), b = as_type<bfloat4>(rows[fi][1][at]);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          left[i] = a[i];
          left[4 + i] = b[i];
        }
        op.run(left, weights, total);
      };
      multiply(0, r0);
      multiply(1, r1);
      multiply(2, r2);
      multiply(3, r3);
    });
  }
  each([&](ushort fi, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kMatrixRuns);
      sums[fi * GGUF_FRAGMENT_ROWS + coord.y + offset.y][sg * 32 + coord.x + offset.x] = total[e];
    }
  });
}
// trellis_tile_sums on these strips, which take an expert's only tile of one or two rows too: their weights decode in
// registers, where column sums do not pay.
template <ushort TileRows, class StripOf, class Finish>
inline void trellis_tile_sums(device const bfloat *x, uint input_size, uint code, uint live, bool, uint local0,
                              StripOf strip_of, uint sg, uint lane, threadgroup TrellisWideSums &sums, Finish finish) {
  static_assert(TileRows == 2 * GGUF_FRAGMENT_ROWS, "tiles of one fragment or two");
  if (live <= GGUF_FRAGMENT_ROWS) trellis_wide_walk<1>(x, input_size, code, live, local0, strip_of, sg, lane, sums);
  else trellis_wide_walk<2>(x, input_size, code, live, local0, strip_of, sg, lane, sums);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < live; r += kTrellisWideStrips) finish(r, [&](uint j) { return sums[r][j * 32 + lane]; });
}

// An expert pass: threadgroup (x, y) runs output block x % (output_size / 128) of tensor x / (output_size / 128) of
// tile y's expert's projection (MoeTrellisPassParams: the gate and up, or the down) over the tile's rotated rows
// (moe_trellis_rotate's, with their block sums sums_offset bytes on), transformed (trellis_output) and times the
// expert's scale, into the tile's rows of `output` in bf16, as the GGUF passes round them: [grouped row][gate, then
// up], which the down pass's rotation reads, or the down's outputs, which the combine reads. Grid (the tensors' output
// blocks, tiles), the pass's grid of live tiles; moe_trellis_threads(TileRows, Staged) threads, or on the strips of 32
// columns (Wide) MOE_TRELLIS_WIDE_THREADS; the codes function constants GGUF_CONSTANT_FORMAT0-2.
// The gate and up in threadgroups of their own, as the down's: side by side in one threadgroup, each over all of K,
// they took 9% more time on the passes of a decode cycle than in two K parts each (35B oQ3h, 16-core M5 Pro).
template <ushort TileRows, bool Staged, bool Wide>
kernel void moe_trellis_pass(device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                             device const uint *tile_count [[buffer(2)]], device const uint *slots [[buffer(3)]],
                             device const float *expert_scales [[buffer(4)]],
                             device const uchar *tiles0 [[buffer(5)]], device const uchar *signs0 [[buffer(6)]],
                             device const uchar *scales0 [[buffer(7)]], device const uchar *tiles1 [[buffer(8)]],
                             device const uchar *signs1 [[buffer(9)]], device const uchar *scales1 [[buffer(10)]],
                             device bfloat *output [[buffer(11)]], constant MoeTrellisPassParams &p [[buffer(12)]],
                             constant ulong *chunks [[buffer(13)]], uint2 group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  static_assert(!Wide || !Staged, "strips of 32 columns decode in registers");
  using Shared = TrellisPassShared<moe_trellis_parts(TileRows, Staged), Staged>;
  threadgroup conditional_t<Wide, TrellisWideSums, Shared> shared;
  const MoeTileDescriptor tile = tiles[t];
  if (!moe_expert_in_range(p.tiles, tile.expert, p.experts)) return;
  const uint K = p.input_size, N = p.output_size, blocks = N / TRELLIS_OUTPUT_BLOCK;
  const uint tensor = group.x / blocks, local0 = group.x % blocks * TRELLIS_OUTPUT_BLOCK, z = p.projection + tensor;
  const uint stride = (p.projection == 0 ? 2 : 1) * N, rotation_blocks = K / p.block;
  const TrellisExpertTensor w = trellis_expert(tile.expert, z, p, slots, chunks, tensor ? tiles1 : tiles0,
                                               tensor ? signs1 : signs0, tensor ? scales1 : scales0);
  device const float *sums =
      reinterpret_cast<device const float *>(reinterpret_cast<device const uchar *>(input) + p.sums_offset);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, z);
  const auto project = [&](uint code) {
    const uint strip_words = K / 16 * trellis_words(code);
    bool column = false;
    if constexpr (Staged) column = moe_column_tile(tiles, t);
    trellis_tile_sums<TileRows>(
        input + ulong(tile.first_row) * K, K, code, tile.rows, column, local0,
        [&](uint strip) { return w.tiles + ulong(strip) * strip_words; }, sg, lane, shared,
        [&](uint r, auto sum) {
          const uint row = tile.first_row + r;
          float4 v;
#pragma unroll
          for (uint j = 0; j < 4; ++j) v[j] = sum(j);
          v = trellis_output(v, trellis_correction(code, sums + ulong(row) * rotation_blocks, rotation_blocks), w.scales,
                             w.signs + K / 32, local0, lane) *
              scale;
#pragma unroll
          for (uint j = 0; j < 4; ++j) output[ulong(row) * stride + tensor * N + local0 + j * 32 + lane] = bfloat(v[j]);
        });
  };
  if (kFusedFormat0 == 0) project(w.code);
  else trellis_codes()(w.code, project);
}

#define MOE_TRELLIS_PASS(Name, R, Staged, Wide)                                                                        \
  template [[host_name(Name)]] kernel void moe_trellis_pass<R, Staged, Wide>(                                          \
      device const bfloat *, device const MoeTileDescriptor *, device const uint *, device const uint *,              \
      device const float *, device const uchar *, device const uchar *, device const uchar *, device const uchar *,    \
      device const uchar *, device const uchar *, device bfloat *, constant MoeTrellisPassParams &, constant ulong *, \
      uint2, uint, uint);
MOE_TRELLIS_PASS("moe_trellis_pass_m16", 16, false, false)
MOE_TRELLIS_PASS("moe_trellis_pass_m32", 32, false, false)
MOE_TRELLIS_PASS("moe_trellis_pass_sm16", 16, true, false)
MOE_TRELLIS_PASS("moe_trellis_pass_sm32", 32, true, false)
MOE_TRELLIS_PASS("moe_trellis_pass_w32", 32, false, true)
#undef MOE_TRELLIS_PASS
