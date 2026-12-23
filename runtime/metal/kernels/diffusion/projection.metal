// The projections of a diffusion transformer block (metal/abi/Diffusion.h):
// sums[row][output] = rows W^T + bias, plus an adapter's update, stored
// through the epilogue of their place in the block:
//   heads     queries, keys and values [head][row][dimension] bf16, queries
//             and keys normalized by RMS and rotated; of heads of 256
//             dimensions, whose planes are tiles apart, the sums, which
//             diffusion_wide_heads normalizes and rotates once all are there
//   residual  residual[row] += gate[class[row]] sums, fp32
//   values    the sums, bf16, for another projection to multiply, or of an
//             update that has a norm: a row's size is known only once all its
//             tiles are there
//   swiglu    silu(gate) value, bf16, W the gate's outputs then the value's
//   gated     the same of gates that `values` wrote where these go
//   sums      the sums, fp32
// of int8 weights and rows (diffusion_rows_int8), whose sums are int32 until
// one scale a row and one an output end them, or of bf16 rows and weights of
// either type, whose sums are fp32. A threadgroup computes kDiffusionTileRows x
// DIFFUSION_TILE_OUTPUTS sums on DIFFUSION_TILE_SIMDGROUPS simdgroups; it reads
// whole row tiles and stores the dispatch's rows alone. Grid {output tiles x row
// tiles}.
//
// An adapter's update is a projection too, in the rows' type, of the rows its
// first projection makes (diffusion_sums, then diffusion_rows). It follows
// the weights' sums, so that none of its registers is taken through them.
//
// Rows that are there already, the Neural Engine's sums (diffusion/
// AneProgram.hpp) or an update's values, go through the same epilogues, by the
// kernels at the end.
#include "metal/kernels/diffusion/tiles.h"
#include "metal/kernels/diffusion/load_four.h"

constant uint kBiased [[function_constant(DIFFUSION_CONSTANT_BIASED)]];
constant uint kAdapted [[function_constant(DIFFUSION_CONSTANT_ADAPTED)]];
constant uint kHeadSize [[function_constant(DIFFUSION_CONSTANT_HEAD_SIZE)]];
constant uint kParted [[function_constant(DIFFUSION_CONSTANT_PARTED)]];
constant uint kNeighbours [[function_constant(DIFFUSION_CONSTANT_NEIGHBOURS)]];
constant uint kNormed [[function_constant(DIFFUSION_CONSTANT_NORMED)]];
constant uint kStepped [[function_constant(DIFFUSION_CONSTANT_STEPPED)]];

constant constexpr int N = DIFFUSION_TILE_OUTPUTS;

// A threadgroup's tile {outputs, rows}, of M rows: DIFFUSION_TILE_WALK row tiles
// down an output tile before the next, so that the threadgroups side by side
// read the same weights.
template <int M>
inline uint2 walked(uint index, constant DiffusionProjectionParams &p) {
  const uint columns = p.outputs / N, rows = (p.rows + M - 1) / M, block = DIFFUSION_TILE_WALK * columns;
  const uint first = index / block, within = index % block;
  const uint height = min(DIFFUSION_TILE_WALK, rows - first * DIFFUSION_TILE_WALK);
  return uint2(within / height, first * DIFFUSION_TILE_WALK + within % height) * uint2(N, M);
}

// Rows and weights, each `stride` values apart, of which the first `inputs`
// multiply, M rows at a time, and the scales of those that are int8.
template <class Row, class Weight, int M>
struct Product {
  using Tile = DiffusionProjectionTile<Row, Weight, M>;
  device Row *rows;
  device Weight *weights;
  device const float *row_scales;
  device const float *output_scales;
  uint inputs, row_stride, weight_stride;

  // The sums of the tile {outputs, rows} at `origin`, or, not `run`, a tile of
  // nothing. In steps they have the bits that they have at once.
  Tile sums(uint2 origin, bool run) const thread {
    DiffusionMatrix<Row> left(rows + ulong(origin.y) * row_stride, dextents<int, 2>(inputs, M),
                              array<int, 2>{1, int(row_stride)});
    DiffusionMatrix<Weight> right(weights + ulong(origin.x) * weight_stride, dextents<int, 2>(inputs, N),
                                  array<int, 2>{1, int(weight_stride)});
    auto a = left.template slice<dynamic_extent, M>(0, 0);
    auto w = right.template slice<dynamic_extent, N>(0, 0);
    Tile tile;
    if (run) {
#pragma unroll
      for (ushort i = 0; i < tile.get_capacity(); ++i) tile[i] = 0;
      if (kStepped) {
        add_steps(origin, tile);
      } else {
        DiffusionProject<M> operation;
        operation.run(a, w, tile);
      }
    }
    return tile;
  }
  // Adds the products to a tile a step of inputs at a time, before each of which
  // the threadgroup's simdgroups wait for each other (diffusion::ProductPlan).
  void add_steps(uint2 origin, thread Tile &tile) const thread {
    DiffusionProject<M, DiffusionMode::multiply_accumulate> operation;
    for (uint first = 0; first < inputs; first += DIFFUSION_STEP_INPUTS) {
      threadgroup_barrier(mem_flags::mem_none);
      const int count = min(DIFFUSION_STEP_INPUTS, inputs - first);
      DiffusionMatrix<Row> left(rows + ulong(origin.y) * row_stride + first, dextents<int, 2>(count, M),
                                array<int, 2>{1, int(row_stride)});
      DiffusionMatrix<Weight> right(weights + ulong(origin.x) * weight_stride + first, dextents<int, 2>(count, N),
                                    array<int, 2>{1, int(weight_stride)});
      auto a = left.template slice<dynamic_extent, M>(0, 0);
      auto w = right.template slice<dynamic_extent, N>(0, 0);
      operation.run(a, w, tile);
    }
  }
  // A run of a tile's sums, finished.
  float4 finish(thread Tile &tile, ushort i, ushort lane, uint row, uint output) const thread {
    float4 sums = float4(diffusion_run<DiffusionSum<Row>>(tile, i, lane));
    if (is_same_v<Row, int8_t>) sums *= row_scales[row];
    if (is_same_v<Weight, int8_t>) sums *= load4(output_scales + output);
    return sums;
  }
};

// The buffers of every projection.
#define PROJECTION_BUFFERS                                                    \
  device Row *rows [[buffer(0)]], device Weight *weights [[buffer(1)]], device const float *row_scales [[buffer(2)]], \
      device const float *output_scales [[buffer(3)]], device const float *bias [[buffer(4)]], \
      device Row *adapter_rows [[buffer(5)]], device Row *adapter_weights [[buffer(6)]], \
      device const float *adapter_row_scales [[buffer(7)]], device const float *adapter_output_scales [[buffer(8)]]

template <class Row, class Weight>
struct Projection {
  static constant constexpr int M = kDiffusionTileRows<Row, Weight>;
  Product<Row, Weight, M> weights;
  Product<Row, Row, M> adapter;
  device const float *bias;
  constant DiffusionProjectionParams &p;
  ushort lane;

  static uint2 origin(uint index, constant DiffusionProjectionParams &p) { return walked<M>(index, p); }
  // Computes the tile {outputs, rows} at `origin`, whose outputs lie in `part`
  // of the adapter's, and runs body(row, output, value) for each four
  // consecutive outputs of a row that a lane holds. The values of rows past the
  // last mean nothing, and only a body skips them: with a skip ahead of the
  // sums, Metal's shader validation lost some of them in dispatches of 1797 rows
  // (M5 Pro, macOS 26.5 and 27.2), though plain runs never did.
  template <class Body>
  void each(uint2 origin, uint part, Body body) const thread {
    Product<Row, Row, M> update = adapter;
    update.rows += p.parts[part].first;
    update.inputs = p.parts[part].count;
    auto sums = weights.sums(origin, true);
    auto updates = update.sums(origin, kAdapted);
#pragma unroll
    for (ushort i = 0; i < sums.get_capacity(); i += 4) {
      const ushort2 at = diffusion_run_place(sums, i, lane);
      const uint row = origin.y + at.y, output = origin.x + at.x;
      float4 value = weights.finish(sums, i, lane, row, output);
      if (kBiased) value += load4(bias + output);
      if (kAdapted) value += adapter.finish(updates, i, lane, row, output);
      body(row, output, value);
    }
  }
  // Writes the values of a tile to `tile` [row][output].
  void store(uint2 origin, uint part, threadgroup bfloat *tile) const thread {
    each(origin, part, [&](uint row, uint output, float4 value) {
      store4(tile + (row - origin.y) * N + output - origin.x, value);
    });
  }
};
// How far apart the rows of inputs are. Where they are whole, the compiler has
// to see that this is their width: from two values, equal or not, it makes
// code that loses products under Metal's shader validation (M5 Pro).
inline uint input_stride(constant DiffusionProjectionParams &p) { return kParted ? p.stride : p.inputs; }
#define PROJECTION                                                            \
  Projection<Row, Weight> {                                                   \
    {rows + p.first_input, weights + p.first_input, row_scales, output_scales, p.inputs, input_stride(p), \
     input_stride(p)},                                                        \
        {adapter_rows, adapter_weights, adapter_row_scales, adapter_output_scales, 0, p.adapter_stride, \
         p.adapter_inputs},                                                   \
        bias, p, lane                                                         \
  }

template <class Row, class Weight>
kernel void diffusion_residual(PROJECTION_BUFFERS, device float *residual [[buffer(9)]],
                               device const ushort *classes [[buffer(10)]],
                               device const bfloat *modulation [[buffer(11)]],
                               constant DiffusionProjectionParams &p [[buffer(12)]],
                               uint index [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  const Projection<Row, Weight> projection = PROJECTION;
  projection.each(projection.origin(index, p), 0, [&](uint row, uint output, float4 value) {
    if (row >= p.rows) return;
    device const bfloat *gate =
        modulation + (ulong(classes[row]) * DIFFUSION_MODULATION_ROWS + p.gate_row) * p.outputs + output;
    *reinterpret_cast<device float4 *>(residual + ulong(row) * p.outputs + output) += load4(gate) * value;
  });
}

// The inputs' first part writes the rows, and the others add to them.
template <class Row, class Weight>
kernel void diffusion_values(PROJECTION_BUFFERS, device bfloat *values [[buffer(9)]],
                             constant DiffusionProjectionParams &p [[buffer(10)]],
                             uint index [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const Projection<Row, Weight> projection = PROJECTION;
  projection.each(projection.origin(index, p), 0, [&](uint row, uint output, float4 value) {
    if (row >= p.rows) return;
    device bfloat *to = values + ulong(row) * p.outputs + output;
    store4(to, kParted && p.first_input ? load4(to) + value : value);
  });
}

template <class Row, class Weight>
kernel void diffusion_sums(PROJECTION_BUFFERS, device float *sums [[buffer(9)]],
                           constant DiffusionProjectionParams &p [[buffer(10)]],
                           uint index [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  const Projection<Row, Weight> projection = PROJECTION;
  projection.each(projection.origin(index, p), 0, [&](uint row, uint output, float4 value) {
    if (row >= p.rows) return;
    *reinterpret_cast<device float4 *>(sums + ulong(row) * p.outputs + output) = value;
  });
}

inline float4 swiglu(float4 gate, float4 value) { return gate * value / (1.0f + precise::exp(-gate)); }

template <class Row, class Weight>
kernel void diffusion_swiglu(PROJECTION_BUFFERS, device bfloat *hidden [[buffer(9)]],
                             constant DiffusionProjectionParams &p [[buffer(10)]],
                             uint index [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const Projection<Row, Weight> projection = PROJECTION;
  const uint2 origin = projection.origin(index, p), valued = origin + uint2(p.outputs, 0);
  // The gates wait here for their values: in registers beside the values'
  // sums they took the dispatch 19% more time (16-core M5 Pro, 8056 rows).
  threadgroup bfloat gates[projection.M * N];
  projection.store(origin, 0, gates);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  projection.each(valued, 1, [&](uint row, uint output, float4 value) {
    if (row >= p.rows) return;
    const float4 gate = load4(gates + (row - valued.y) * N + output - valued.x);
    store4(hidden + ulong(row) * p.outputs + output - p.outputs, swiglu(gate, value));
  });
}

template <class Row, class Weight>
kernel void diffusion_gated(PROJECTION_BUFFERS, device bfloat *hidden [[buffer(9)]],
                            constant DiffusionProjectionParams &p [[buffer(10)]],
                            uint index [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  const Projection<Row, Weight> projection = PROJECTION;
  projection.each(projection.origin(index, p) + uint2(p.outputs, 0), 1, [&](uint row, uint output, float4 value) {
    if (row >= p.rows) return;
    device bfloat *to = hidden + ulong(row) * p.outputs + output - p.outputs;
    store4(to, swiglu(load4(to), value));
  });
}

// The dimensions of a head that lie together: all, or a plane's.
constant uint kPlane = kHeadSize == DIFFUSION_ATTENTION_WIDE_HEAD ? DIFFUSION_ATTENTION_HEAD : kHeadSize;

// The sum over a head's lanes: the simdgroup's, or for heads of 64
// dimensions its half's.
inline float head_sum(float value) {
  if (kHeadSize == 128) return simd_sum(value);
#pragma unroll
  for (ushort bit = 1; bit < 16; bit *= 2) value += simd_shuffle_xor(value, bit);
  return value;
}

// Where the heads of a projection go, and what they go through.
struct Heads {
  device bfloat *queries, *keys, *values;
  device const bfloat *query_norm, *key_norm;
  device const float *rotary;
  constant DiffusionProjectionParams &p;

  // The part of the outputs that a tile's heads lie in: queries, keys or values.
  uint part(uint2 origin) const thread {
    const uint first = origin.x / kPlane;
    return first < p.query_heads ? 0 : first < p.query_heads + p.key_heads ? 1 : 2;
  }
  // Stores the tile {outputs, rows} at `origin`, of M rows, whose four sums from
  // `column` on of row `r` load(r, column) gives: a simdgroup a row, a lane four
  // consecutive dimensions of a head.
  template <int M, class Load>
  void store(uint2 origin, ushort simdgroup, ushort lane, Load load) const thread {
    const uint part = Heads::part(origin), column = lane * 4u, dimension = column % kPlane;
    const uint head = (origin.x + column) / kPlane - (part > 1 ? p.key_heads : 0) - (part ? p.query_heads : 0);
    device bfloat *destination = part == 0 ? queries : part == 1 ? keys : values;
    const float4 weight = part == 0 ? load4(query_norm + dimension) : part == 1 ? load4(key_norm + dimension) : 1.0f;
    const uint half_rotary = p.rotary / 2;
    for (uint row = origin.y + simdgroup; row < min(origin.y + M, p.rows); row += DIFFUSION_TILE_SIMDGROUPS) {
      float4 value = load(row - origin.y, column);
      if (part < 2 && kHeadSize == kPlane) {
        value *= rsqrt(head_sum(dot(value, value)) / float(kHeadSize) + p.epsilon) * weight;
        if (kNeighbours) {
          if (dimension < p.rotary) {
            device const float *angle = rotary + ulong(row) * p.rotary + dimension / 2;
            const float2 cosine(angle[0], angle[1]), sine(angle[half_rotary], angle[half_rotary + 1]);
            value = value * cosine.xxyy + float4(-value.y, value.x, -value.w, value.z) * sine.xxyy;
          }
        } else if (p.rotary) {
          const ushort lanes = ushort(half_rotary / 4);
          const float4 after = simd_shuffle_down(value, lanes), before = simd_shuffle_up(value, lanes);
          if (dimension < p.rotary) {
            const bool leading = dimension < half_rotary;
            device const float *angle =
                rotary + ulong(row) * p.rotary + (leading ? dimension : dimension - half_rotary);
            const float4 cosine = load4(angle), sine = load4(angle + half_rotary);
            value = leading ? value * cosine - after * sine : value * cosine + before * sine;
          }
        }
      }
      store4(destination + ulong(head) * p.head_stride + ulong(row) * kPlane + dimension, value);
    }
  }
};

template <class Row, class Weight>
kernel void diffusion_heads(PROJECTION_BUFFERS, device bfloat *queries [[buffer(9)]],
                            device bfloat *keys [[buffer(10)]], device bfloat *values [[buffer(11)]],
                            device const bfloat *query_norm [[buffer(12)]],
                            device const bfloat *key_norm [[buffer(13)]],
                            device const float *rotary [[buffer(14)]],
                            constant DiffusionProjectionParams &p [[buffer(15)]],
                            uint index [[threadgroup_position_in_grid]],
                            ushort simdgroup [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  const Projection<Row, Weight> projection = PROJECTION;
  const Heads heads{queries, keys, values, query_norm, key_norm, rotary, p};
  const uint2 origin = projection.origin(index, p);
  threadgroup bfloat tile[projection.M * N];
  projection.store(origin, heads.part(origin), tile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  heads.store<projection.M>(origin, simdgroup, lane,
                            [&](uint row, uint column) { return load4(tile + row * N + column); });
}

// Normalizes and rotates queries and keys of heads of two planes, whose
// dimension i turns with 128 + i: a simdgroup a row, a lane four of each plane.
// Grid {tiles of rows, heads, 2}: z = 0 the queries, z = 1 the keys.
kernel void diffusion_wide_heads(device bfloat *queries [[buffer(0)]], device bfloat *keys [[buffer(1)]],
                                 device const bfloat *query_norm [[buffer(2)]],
                                 device const bfloat *key_norm [[buffer(3)]],
                                 device const float *rotary [[buffer(4)]],
                                 constant DiffusionProjectionParams &p [[buffer(5)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint M = DIFFUSION_TILE_ROWS;
  const uint dimension = lane * 4u;
  device const bfloat *norm = (group.z ? key_norm : query_norm) + dimension;
  const float4 weight = load4(norm), second_weight = load4(norm + N);
  device bfloat *planes = (group.z ? keys : queries) + ulong(group.y) * 2 * p.head_stride + dimension;
  for (uint row = group.x * M + simdgroup; row < min((group.x + 1) * M, p.rows); row += DIFFUSION_TILE_SIMDGROUPS) {
    device bfloat *to = planes + ulong(row) * N, *second_to = to + p.head_stride;
    float4 value = load4(to), second = load4(second_to);
    const float inverse =
        rsqrt(simd_sum(dot(value, value) + dot(second, second)) / float(2 * N) + p.epsilon);
    value *= inverse * weight;
    second *= inverse * second_weight;
    device const float *angle = rotary + ulong(row) * 2 * N + dimension;
    const float4 cosine = load4(angle), sine = load4(angle + N);
    store4(to, value * cosine - second * sine);
    store4(second_to, second * cosine + value * sine);
  }
}

// Rows that are computed, `stride` values from one to the next: an update's in
// bf16, or the Neural Engine's fp16 sums, of which the one past the `outputs` is
// the scale of the others. One of these that is not finite sets `spoiled`.
template <class T>
struct ComputedRows {
  device const T *rows;
  device atomic_uint *spoiled;
  constant DiffusionProjectionParams &p;

  float4 at(uint row, uint output) const thread {
    device const T *from = rows + ulong(row) * p.stride;
    if constexpr (is_same_v<T, bfloat>) {
      return load4(from + output);
    } else {
      const half4 sums = load4(from + output);
      const half scale = from[p.outputs];
      if (any((as_type<ushort4>(sums) & 0x7c00) == 0x7c00) || (as_type<ushort>(scale) & 0x7c00) == 0x7c00)
        atomic_store_explicit(spoiled, 1u, memory_order_relaxed);
      return float4(sums) * float(scale);
    }
  }
};

// Adds rows to the residual as diffusion_residual does or, kNormed, with
//   residual[row] += gate[class[row]] RMSNorm(row) (x) norm
// Grid {rows}, a thread four outputs of each 512.
template <class T>
kernel void diffusion_residual_rows(device const T *rows [[buffer(0)]], device atomic_uint *spoiled [[buffer(1)]],
                                    device float *residual [[buffer(2)]], device const ushort *classes [[buffer(3)]],
                                    device const bfloat *modulation [[buffer(4)]],
                                    device const bfloat *norm [[buffer(5)]],
                                    constant DiffusionProjectionParams &p [[buffer(6)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                    ushort simdgroups [[simdgroups_per_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float shared[DIFFUSION_RESIDUAL_ROW_THREADS / 32];
  const ComputedRows<T> computed{rows, spoiled, p};
  const uint first = (simdgroup * 32 + lane) * 4, step = DIFFUSION_RESIDUAL_ROW_THREADS * 4;
  float inverse = 1.0f;
  if (kNormed) {
    float sum = 0.0f;
    for (uint output = first; output < p.outputs; output += step) {
      const float4 value = computed.at(row, output);
      sum += dot(value, value);
    }
    sum = simd_sum(sum);
    if (lane == 0) shared[simdgroup] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (ushort s = 0; s < simdgroups; ++s) sum += shared[s];
    inverse = rsqrt(sum / float(p.outputs) + p.epsilon);
  }
  device const bfloat *gates =
      modulation + (ulong(classes[row]) * DIFFUSION_MODULATION_ROWS + p.gate_row) * p.outputs;
  for (uint output = first; output < p.outputs; output += step) {
    float4 value = computed.at(row, output);
    if (kNormed) value *= inverse * load4(norm + output);
    *reinterpret_cast<device float4 *>(residual + ulong(row) * p.outputs + output) += load4(gates + output) * value;
  }
}
#define RESIDUAL_ROWS(name, type)                                             \
  template [[host_name("diffusion_residual_rows_" #name)]] kernel void diffusion_residual_rows<type>( \
      device const type *, device atomic_uint *, device float *, device const ushort *, device const bfloat *, \
      device const bfloat *, constant DiffusionProjectionParams &, uint, ushort, ushort, ushort);
RESIDUAL_ROWS(ane, half)
RESIDUAL_ROWS(bf16, bfloat)

// The grid and threads of diffusion_heads.
kernel void diffusion_heads_ane(device const half *rows [[buffer(0)]], device atomic_uint *spoiled [[buffer(1)]],
                                device bfloat *queries [[buffer(2)]], device bfloat *keys [[buffer(3)]],
                                device bfloat *values [[buffer(4)]], device const bfloat *query_norm [[buffer(5)]],
                                device const bfloat *key_norm [[buffer(6)]], device const float *rotary [[buffer(7)]],
                                constant DiffusionProjectionParams &p [[buffer(8)]],
                                uint index [[threadgroup_position_in_grid]],
                                ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  const ComputedRows<half> computed{rows, spoiled, p};
  const Heads heads{queries, keys, values, query_norm, key_norm, rotary, p};
  const uint2 origin = walked<DIFFUSION_TILE_ROWS>(index, p);
  heads.store<DIFFUSION_TILE_ROWS>(origin, simdgroup, lane, [&](uint row, uint column) {
    return computed.at(origin.y + row, origin.x + column);
  });
}

#define DIFFUSION_BUFFERS(row, weight)                                        \
  device row *, device weight *, device const float *, device const float *, device const float *, device row *, \
      device row *, device const float *, device const float *
#define DIFFUSION_BLOCK_PROJECTIONS(name, row, weight)                        \
template [[host_name("diffusion_residual_" #name)]] kernel void diffusion_residual<row, weight>( \
    DIFFUSION_BUFFERS(row, weight), device float *, device const ushort *, device const bfloat *, \
    constant DiffusionProjectionParams &, uint, ushort);                              \
template [[host_name("diffusion_swiglu_" #name)]] kernel void diffusion_swiglu<row, weight>( \
    DIFFUSION_BUFFERS(row, weight), device bfloat *, constant DiffusionProjectionParams &, uint, ushort); \
template [[host_name("diffusion_heads_" #name)]] kernel void diffusion_heads<row, weight>( \
    DIFFUSION_BUFFERS(row, weight), device bfloat *, device bfloat *, device bfloat *, device const bfloat *, \
    device const bfloat *, device const float *, constant DiffusionProjectionParams &, uint, ushort, ushort);
#define DIFFUSION_PROJECTIONS(name, type)                                     \
DIFFUSION_BLOCK_PROJECTIONS(name, type, type)                                 \
template [[host_name("diffusion_values_" #name)]] kernel void diffusion_values<type, type>( \
    DIFFUSION_BUFFERS(type, type), device bfloat *, constant DiffusionProjectionParams &, uint, ushort); \
template [[host_name("diffusion_sums_" #name)]] kernel void diffusion_sums<type, type>( \
    DIFFUSION_BUFFERS(type, type), device float *, constant DiffusionProjectionParams &, uint, ushort);
DIFFUSION_PROJECTIONS(int8, int8_t)
DIFFUSION_PROJECTIONS(bf16, bfloat)
template [[host_name("diffusion_gated_bf16")]] kernel void diffusion_gated<bfloat, bfloat>(
    DIFFUSION_BUFFERS(bfloat, bfloat), device bfloat *, constant DiffusionProjectionParams &, uint, ushort);
// Of a text encoder's blocks.
DIFFUSION_BLOCK_PROJECTIONS(bf16_int8, bfloat, int8_t)
