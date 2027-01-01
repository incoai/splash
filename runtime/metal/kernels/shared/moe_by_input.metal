// The down pass of experts whose activation leaves most of its inputs 0, over planes by input (GGUF_FMT_BY_INPUT):
// 8-row tiles read the weights of nonzero inputs alone, 32-row tiles each weight once for all their rows.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/quant_formats.h"

// FmtMXFP4's scale of each of four exponents.
static inline float4 by_input_scales(uint exponents) {
  const uint4 e = uint4(as_type<uchar4>(exponents));
  return as_type<float4>(select((e - 1) << 23, uint4(0x00200000u) << e, e < 2));
}
struct ByInputPlanes {
  device const uchar *codes, *exponents;
};
// From output `origin` of its expert on, which starts a byte of codes.
static inline ByInputPlanes by_input_planes(constant MoeGgufExpertParams &p, constant ulong *chunks,
                                            device const uint *slots, uint expert, uint origin) {
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[expert], 2);
  const ulong row = ulong(c.local) * p.output_size + origin / QUANT_INPUT_ROWS * QUANT_INPUT_ROWS;
  const uint at = origin % QUANT_INPUT_ROWS;
  return {c.w0 + row * p.input_size / 2 + at / 2, c.meta + row * (p.input_size / 32) + at};
}

// A threadgroup computes QUANT_INPUT_ROWS outputs of two rows of a tile, each simdgroup over its share of the inputs: a
// line of codes is 32 lanes' words. A row's outputs do not depend on the other's, as a 0 adds nothing.
constant constexpr uint kShares = MOE_ACTIVE_THREADS / 32, kLines = 4;
[[max_total_threads_per_threadgroup(MOE_ACTIVE_THREADS)]] kernel void moe_expert_by_input_active_down(
    device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
    device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
    constant MoeGgufExpertParams &p [[buffer(6)]], constant ulong *chunks [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint share [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 sums[kShares][2][64];
  threadgroup half2 pairs[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint N = p.output_size, K = p.input_size, blocks = N / QUANT_INPUT_ROWS;
  const uint origin = group.x % blocks * QUANT_INPUT_ROWS, first = group.x / blocks * 2;
  if (first >= tile.rows) return;
  quant_pair_table<FmtMXFP4>(pairs, share * 32 + lane, MOE_ACTIVE_THREADS);
  const ByInputPlanes planes = by_input_planes(p, chunks, slots, tile.expert, origin);
  device const uint *codes = (device const uint *)planes.codes + lane;
  device const uint2 *exponents = (device const uint2 *)planes.exponents + lane;
  const bool two = tile.rows - first > 1;
  device const bfloat *x0 = input + ulong(tile.first_row + first) * K + lane, *x1 = two ? x0 + K : x0;
  float4 low0 = 0, high0 = 0, low1 = 0, high1 = 0;
  const uint inputs = K / 32 / kShares, begin = share * inputs, end = begin + inputs;
  float next0 = float(x0[begin * 32]), next1 = two ? float(x1[begin * 32]) : 0.0f;
  uint2 next_e = exponents[begin * 32];
  for (uint k = begin; k < end; ++k) {
    const float v0 = next0, v1 = next1;
    const uint2 e = next_e;
    if (k + 1 < end) {
      next0 = float(x0[(k + 1) * 32]);
      if (two) next1 = float(x1[(k + 1) * 32]);
      next_e = exponents[(k + 1) * 32];
    }
    uint active = uint(ulong(simd_vote::vote_t(simd_ballot(v0 != 0.0f || v1 != 0.0f))));
    if (!active) continue;
    float4 l0 = 0, h0 = 0, l1 = 0, h1 = 0;
    device const uint *lines = codes + k * 32 * (QUANT_INPUT_LINE_BYTES / 4);
    do {
      // Several lines at once, so that their loads overlap.
      uint words[kLines];
      float a0[kLines], a1[kLines];
#pragma unroll
      for (uint i = 0; i < kLines; ++i) {
        const uint n = active ? ctz(active) : 0;
        words[i] = lines[n * (QUANT_INPUT_LINE_BYTES / 4)];
        a0[i] = active ? simd_shuffle(v0, ushort(n)) : 0.0f;
        a1[i] = two && active ? simd_shuffle(v1, ushort(n)) : 0.0f;
        active &= active - 1;
      }
#pragma unroll
      for (uint i = 0; i < kLines; ++i) {
        const uchar4 c = as_type<uchar4>(words[i]);
        const float4 l = float4(half4(pairs[c.x], pairs[c.y])), h = float4(half4(pairs[c.z], pairs[c.w]));
        l0 = l0 + l * a0[i];
        h0 = h0 + h * a0[i];
        if (two) {
          l1 = l1 + l * a1[i];
          h1 = h1 + h * a1[i];
        }
      }
    } while (active);
    const float4 sl = by_input_scales(e.x), sh = by_input_scales(e.y);
    low0 = low0 + l0 * sl;
    high0 = high0 + h0 * sh;
    if (two) {
      low1 = low1 + l1 * sl;
      high1 = high1 + h1 * sh;
    }
  }
  sums[share][0][2 * lane] = low0;
  sums[share][0][2 * lane + 1] = high0;
  sums[share][1][2 * lane] = low1;
  sums[share][1][2 * lane + 1] = high1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (share >= (two ? 2u : 1u)) return;
  float4 low = 0, high = 0;
#pragma unroll
  for (uint i = 0; i < kShares; ++i) {
    low = low + sums[i][share][2 * lane];
    high = high + sums[i][share][2 * lane + 1];
  }
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device bfloat4 *to = (device bfloat4 *)(output + ulong(tile.first_row + first + share) * N + origin) + 2 * lane;
  to[0] = bfloat4(low * scale);
  to[1] = bfloat4(high * scale);
}

// The staged tile (gguf_staged_steps), whose stage is transposed: a lane stages its input's 32 outputs, by the
// scales that each lane worked out for its own. The products and their order, and so the outputs, are those over planes
// by row: halves hold the scales from 2^-24 to 2^15 exactly, and a smaller one's weights are under 4e-7.
constant constexpr ushort kStep = GGUF_STAGED_STEP, kColumns = GGUF_STAGED_COLUMNS, kStage = kStep * kColumns;
static_assert(kStep == 32 && kColumns == 32, "a lane stages one input");
static inline auto by_input_stage(threadgroup half *stage) {
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b(stage, dextents<int, 2>{kColumns, kStep},
                                                              array<int, 2>{1, kColumns});
  return b.slice<kColumns, kStep>(0, 0);
}
[[max_total_threads_per_threadgroup(MOE_BY_INPUT_THREADS)]] kernel void moe_expert_by_input_down(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
    device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
    constant MoeGgufExpertParams &p [[buffer(6)]], constant ulong *chunks [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stages[MOE_BY_INPUT_THREADS / 32 * 2 * kStage];
  threadgroup half4 scales[MOE_BY_INPUT_THREADS / 32][kColumns / 4];
  threadgroup half2 pairs[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  quant_pair_table<FmtMXFP4>(pairs, simd_group * 32 + lane, MOE_BY_INPUT_THREADS);
  const uint N = p.output_size, K = p.input_size, steps = K / kStep;
  const uint origin = group.x * MOE_BY_INPUT_THREADS + simd_group * kColumns;
  const ByInputPlanes planes = by_input_planes(p, chunks, slots, tile.expert, origin);
  device const uchar *codes = planes.codes + lane * QUANT_INPUT_LINE_BYTES, *exponents = planes.exponents + lane;
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device bfloat *x = input + ulong(tile.first_row) * K, *y = output + ulong(tile.first_row) * N + origin + lane;
  threadgroup half *stage = stages + simd_group * 2 * kStage;
  threadgroup half4 *by = scales[simd_group];
  moe_live_rows<32>(tile.rows, [&](auto live) {
    constexpr ushort R = decltype(live)::value;
    constexpr auto descriptor =
        matmul2d_descriptor(R, kColumns, kStep, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<1>> operation;
    auto a = staged_input<R>(x, K);
    auto b0 = by_input_stage(stage), b1 = by_input_stage(stage + kStage);
    auto first = a.template slice<kStep, R>(0, 0);
    auto acc = operation.template get_destination_cooperative_tensor<decltype(first), decltype(b0), float>();
    gguf_zero(acc);
    const auto load_codes = [&](uint step) {
      return *(device const uint4 *)(codes + ulong(step) * kStep * QUANT_INPUT_LINE_BYTES);
    };
    uint4 words = load_codes(0);
    uchar exponent = exponents[0];
    for (uint step = 0; step < steps; ++step) {
      ((threadgroup half *)by)[lane] = half(FmtMXFP4::coef(exponent, 0).s.x);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup half4 *to = (threadgroup half4 *)(stage + step % 2 * kStage + lane * kColumns);
#pragma unroll
      for (uint i = 0; i < 4; ++i) {
        const uchar4 c = as_type<uchar4>(words[i]);
        to[2 * i] = half4(pairs[c.x], pairs[c.y]) * by[2 * i];
        to[2 * i + 1] = half4(pairs[c.z], pairs[c.w]) * by[2 * i + 1];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (step + 1 < steps) {
        words = load_codes(step + 1);
        exponent = exponents[ulong(step + 1) * QUANT_INPUT_ROWS];
      }
      auto rows = a.template slice<kStep, R>(step * kStep, 0);
      if (step % 2) operation.run(rows, b1, acc);
      else operation.run(rows, b0, acc);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat *parked = (threadgroup bfloat *)stage;
    gguf_elements(acc, [&](uint row, uint column, float v) { parked[row * kColumns + column] = bfloat(v * scale); });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < min(tile.rows, uint(R)); ++row) y[ulong(row) * N] = parked[row * kColumns + lane];
  });
}
