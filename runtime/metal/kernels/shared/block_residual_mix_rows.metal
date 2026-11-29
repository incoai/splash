#pragma clang fp reassociate(off)
#include "metal/abi/BlockResidualMix.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/block_residual_mix_row.h"
#include "metal/kernels/common/message_gate_normalize.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// Block residual mixes of more than BLOCK_RESIDUAL_MIX_QUERY_ROWS rows
// (metal/abi/BlockResidualMix.h), a prompt chunk's or a decode step's alike:
// a threadgroup of kRowThreads threads a row (and mix of a dispatch's, grid
// y), each thread the columns
// tid + kRowThreads i, in fp32 from the bf16 stack planes and the current
// rows, bf16 (a layer's input) or fp32 (a residual inside a layer): Current,
// the instance's element type, the fp32 one suffixed _f32. A row runs in two
// phases, each a function out of line, which hand over through threadgroup
// memory alone: the row's states' norms and its queries' weights, their
// sums taken in one pass and reduced together, then the outputs from those
// and the states. No thread keeps an array of them across a barrier: an
// inlined mix whose threads each held a row's norms and weights through its
// reductions computed one simdgroup's outputs wrongly, now and then, under
// shader validation (as moe_gate_up_staged in moe_gguf.metal). A call of at
// most that many rows, every one-lane decode step's among them, runs
// block_residual_mix.metal's threadgroup a row and query instead.
constant constexpr uint kRowThreads = BLOCK_RESIDUAL_MIX_ROW_THREADS;
constant constexpr uint kRowSimdgroups = kRowThreads / 32;
constant constexpr uint kRowStates = BLOCK_RESIDUAL_MIX_MAXIMUM_STATES;
constant constexpr uint kRowQueries = BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES;
constant constexpr uint kRowNorms = BLOCK_RESIDUAL_MIX_MAXIMUM_NORMS;

// What a row's phases share in threadgroup memory: a partial per simdgroup
// of each reduction, its own slots each, and the parked values: each state's
// inverse RMS without weights, each query's softmax weight of each state,
// and the norm variant's each output's inverse RMS.
struct MixRowShared {
  float partials[(kRowStates + kRowQueries * kRowStates + kRowNorms) * kRowSimdgroups];
  float inverse[kRowStates];
  float weights[kRowQueries * kRowStates];
  float output_inverse[kRowNorms];
};

// The sum over the threadgroup of each thread's `sum`: per simdgroup, then
// over the simdgroups in order by thread 0, which hands the total to
// `finish` and parks what it returns at `parked`; every thread past the
// second barrier. `partials` holds this reduction's slot a simdgroup.
template <class Finish>
inline void mix_row_reduce(float sum, threadgroup float *partials, threadgroup float *parked, uint tid, uint lane,
                           uint sg, Finish finish) {
  sum = simd_sum(sum);
  if (lane == 0) partials[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kRowSimdgroups; ++g) total += partials[g];
    *parked = finish(total);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Phase one: each state's inverse RMS and each query's score of it, from
// one pass over the row's states that takes each state's squares and each
// query's dot with it (the threads' columns in order), reduced together, as
// block_residual_mix_scores takes a query's: each sum by simd_sum into its
// own slot a simdgroup, then by thread i sum i over the simdgroups; past a
// barrier the score of a normalized state is the dot times the state's
// inverse RMS. Then, by thread 0, the softmax of each query's scaled scores.
// Norms and scores apart took a pass and two barriers a state and a score.
template <class Current, uint MaxQueries = kRowQueries>
__attribute__((noinline)) void mix_row_weights(BlockResidualMixRow<Current> mix, device const float *queries,
                                               constant BlockResidualMixParams &p, uint tid, uint lane, uint sg,
                                               threadgroup MixRowShared &shared) {
  const uint states = mix.states();
  // Each state's squares, then query q's dot with state s at
  // kRowStates + q * kRowStates + s.
  constexpr uint kSums = kRowStates + MaxQueries * kRowStates;
  static_assert(kSums <= kRowThreads, "a thread a sum");
  float sums[kSums];
  for (uint i = 0; i < kSums; ++i) sums[i] = 0.0f;
  const uint hidden = p.hidden;
  const uint queries_n = p.queries;
  if ((hidden & 3u) == 0) {
    const uint quads = hidden / 4;
    for (uint d4 = tid; d4 < quads; d4 += kRowThreads) {
      float4 weights[MaxQueries];
      for (uint q = 0; q < MaxQueries; ++q)
        weights[q] = q < queries_n ? reinterpret_cast<device const float4 *>(queries + ulong(q) * hidden)[d4] : float4(0.0f);
      for (uint s = 0; s < kRowStates; ++s)
        if (s < states) {
          const float4 x = mix.state4(s, d4);
          sums[s] += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
          for (uint q = 0; q < MaxQueries; ++q)
            if (q < queries_n) {
              const float4 p4 = weights[q] * x;
              sums[kRowStates + q * kRowStates + s] += p4.x + p4.y + p4.z + p4.w;
            }
        }
    }
  } else {
    for (uint d = tid; d < hidden; d += kRowThreads) {
      float weights[MaxQueries];
      for (uint q = 0; q < MaxQueries; ++q) weights[q] = q < queries_n ? queries[ulong(q) * hidden + d] : 0.0f;
      for (uint s = 0; s < kRowStates; ++s)
        if (s < states) {
          const float x = mix.state(s, d);
          sums[s] += x * x;
          for (uint q = 0; q < MaxQueries; ++q)
            if (q < queries_n) sums[kRowStates + q * kRowStates + s] += weights[q] * x;
        }
    }
  }
  for (uint s = 0; s < kRowStates; ++s)
    if (s < states) {
      const float sum = simd_sum(sums[s]);
      if (lane == 0) shared.partials[s * kRowSimdgroups + sg] = sum;
    }
  for (uint q = 0; q < MaxQueries; ++q)
    if (q < queries_n)
      for (uint s = 0; s < kRowStates; ++s)
        if (s < states) {
          const uint i = kRowStates + q * kRowStates + s;
          const float sum = simd_sum(sums[i]);
          if (lane == 0) shared.partials[i * kRowSimdgroups + sg] = sum;
        }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < states) {
    float total = 0.0f;
    for (uint g = 0; g < kRowSimdgroups; ++g) total += shared.partials[tid * kRowSimdgroups + g];
    shared.inverse[tid] = rsqrt(total / p.hidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < queries_n) {
    const uint q = tid;
    float w[kRowStates];
    float maximum = -INFINITY;
    for (uint s = 0; s < states; ++s) {
      const uint i = kRowStates + q * kRowStates + s;
      float total = 0.0f;
      for (uint g = 0; g < kRowSimdgroups; ++g) total += shared.partials[i * kRowSimdgroups + g];
      const float score = total * shared.inverse[s];
      w[s] = score;
      maximum = max(maximum, score * p.scale);
    }
    float total = 0.0f;
    for (uint s = 0; s < states; ++s) {
      w[s] = exp(w[s] * p.scale - maximum);
      total += w[s];
    }
    for (uint s = 0; s < states; ++s) shared.weights[q * kRowStates + s] = w[s] / total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Phase two of block_residual_mix_rows: each query's output as fp32 rows,
// reading every state once per column for all queries, and with `normalized`
// fusing message_gate_normalize in the exact quad order without re-reading
// device output or a device barrier.
template <class Current, uint MaxQueries = kRowQueries>
__attribute__((noinline)) void mix_row_outputs(BlockResidualMixRow<Current> mix, device float *output,
                                               device bfloat *normalized, constant BlockResidualMixParams &p,
                                               bool write_normalized, uint row, uint tid, uint lane, uint sg,
                                               threadgroup MixRowShared &shared) {
  const uint states = mix.states();
  const uint queries = p.queries;
  const uint hidden = p.hidden;
  const uint quads = hidden / 4;
  if (write_normalized && (hidden & 3u) == 0) {
    float squares[MaxQueries];
    for (uint q = 0; q < MaxQueries; ++q) squares[q] = 0.0f;
    for (uint d4 = tid; d4 < quads; d4 += kRowThreads) {
      float4 o[MaxQueries];
      for (uint q = 0; q < MaxQueries; ++q) o[q] = float4(0.0f);
      for (uint s = 0; s < states; ++s) {
        const float4 x = mix.state4(s, d4) * shared.inverse[s];
        for (uint q = 0; q < MaxQueries; ++q)
          if (q < queries) o[q] += shared.weights[q * kRowStates + s] * x;
      }
      for (uint q = 0; q < MaxQueries; ++q) {
        if (q >= queries) break;
        const float4 v = o[q];
        reinterpret_cast<device float4 *>(output + (ulong(row) * queries + q) * hidden)[d4] = v;
        squares[q] += v.x * v.x;
        squares[q] += v.y * v.y;
        squares[q] += v.z * v.z;
        squares[q] += v.w * v.w;
      }
    }
    for (uint q = 0; q < queries; ++q) {
      const float sum = simd_sum(squares[q]);
      if (lane == 0) shared.partials[q * kRowSimdgroups + sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < queries) {
      float total = 0.0f;
      for (uint g = 0; g < kRowSimdgroups; ++g) total += shared.partials[tid * kRowSimdgroups + g];
      shared.inverse[tid] = rsqrt(total / hidden + kRmsEpsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each thread re-reads only the exact quads it wrote above (program-order
    // coherent in L1 without a device barrier or an 84-register spill array).
    for (uint d4 = tid; d4 < quads; d4 += kRowThreads) {
      for (uint q = 0; q < MaxQueries; ++q) {
        if (q >= queries) break;
        const ulong base = (ulong(row) * queries + q) * hidden;
        const float4 v = reinterpret_cast<device const float4 *>(output + base)[d4];
        reinterpret_cast<device bfloat4 *>(normalized + base)[d4] = bfloat4(v * shared.inverse[q]);
      }
    }
    return;
  }
  if (!write_normalized && (hidden & 3u) == 0) {
    for (uint d4 = tid; d4 < quads; d4 += kRowThreads) {
      float4 o[MaxQueries];
      for (uint q = 0; q < queries; ++q) o[q] = float4(0.0f);
      for (uint s = 0; s < states; ++s) {
        const float4 x = mix.state4(s, d4) * shared.inverse[s];
        for (uint q = 0; q < queries; ++q) o[q] += shared.weights[q * kRowStates + s] * x;
      }
      for (uint q = 0; q < queries; ++q)
        reinterpret_cast<device float4 *>(output + (ulong(row) * queries + q) * hidden)[d4] = o[q];
    }
    return;
  }
  for (uint d = tid; d < hidden; d += kRowThreads) {
    float o[MaxQueries];
    for (uint q = 0; q < MaxQueries; ++q) o[q] = 0.0f;
    for (uint s = 0; s < states; ++s) {
      const float x = mix.state(s, d) * shared.inverse[s];
      for (uint q = 0; q < MaxQueries; ++q)
        if (q < queries) o[q] += shared.weights[q * kRowStates + s] * x;
    }
    for (uint q = 0; q < MaxQueries; ++q)
      if (q < queries) output[(ulong(row) * queries + q) * hidden + d] = o[q];
  }
  if (write_normalized) {
    threadgroup_barrier(mem_flags::mem_device);
    for (uint q = 0; q < queries; ++q) {
      const ulong out = (ulong(row) * queries + q) * hidden;
      message_gate_normalize<kRowThreads>(output + out, normalized + out, hidden, tid, lane, sg, shared.partials);
    }
  }
}

// Phase two of block_residual_mix_norm_rows: each query's output's inverse
// RMS, then its normalized and weighted bf16 rows, reading every state once
// per column for all queries (and keeping outputs in registers when hidden
// fits in kMaxColIters * kRowThreads).
template <class Current, uint MaxQueries = kRowNorms>
__attribute__((noinline)) void mix_row_norm_outputs(BlockResidualMixRow<Current> mix, device const float *norm0,
                                                    device const float *norm1, device const float *norm2,
                                                    device bfloat *output0, device bfloat *output1,
                                                    device bfloat *output2, constant BlockResidualMixParams &p,
                                                    uint row, uint tid, uint lane, uint sg,
                                                    threadgroup MixRowShared &shared) {
  const uint states = mix.states();
  const uint queries = p.queries;
  const uint hidden = p.hidden;
  device const float *norms[kRowNorms] = {norm0, norm1, norm2};
  device bfloat *outputs[kRowNorms] = {output0, output1, output2};
  constexpr uint kMaxQuadIters = 3;   // 3 * 4 * 256 = 3072 >= 2304
  const uint quads = hidden / 4;
  float squares[MaxQueries];
  for (uint q = 0; q < MaxQueries; ++q) squares[q] = 0.0f;
  if ((hidden & 3u) == 0 && quads <= kMaxQuadIters * kRowThreads) {
    float4 cached[MaxQueries][kMaxQuadIters];
    for (uint it = 0; it < kMaxQuadIters; ++it) {
      const uint d4 = tid + it * kRowThreads;
      if (d4 >= quads) break;
      float4 o[MaxQueries];
      for (uint q = 0; q < MaxQueries; ++q) o[q] = float4(0.0f);
      for (uint s = 0; s < states; ++s) {
        const float4 x = mix.state4(s, d4) * shared.inverse[s];
        for (uint q = 0; q < MaxQueries; ++q)
          if (q < queries) o[q] += shared.weights[q * kRowStates + s] * x;
      }
      for (uint q = 0; q < MaxQueries; ++q) {
        if (q >= queries) break;
        const float4 v = o[q];
        cached[q][it] = v;
        squares[q] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      }
    }
    for (uint q = 0; q < queries; ++q) {
      const float sum = simd_sum(squares[q]);
      if (lane == 0) shared.partials[(kRowStates + kRowQueries * kRowStates + q) * kRowSimdgroups + sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < queries) {
      float total = 0.0f;
      for (uint g = 0; g < kRowSimdgroups; ++g)
        total += shared.partials[(kRowStates + kRowQueries * kRowStates + tid) * kRowSimdgroups + g];
      shared.output_inverse[tid] = rsqrt(total / hidden + kRmsEpsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < kMaxQuadIters; ++it) {
      const uint d4 = tid + it * kRowThreads;
      if (d4 >= quads) break;
      for (uint q = 0; q < MaxQueries; ++q) {
        if (q >= queries) break;
        const float4 n4 = reinterpret_cast<device const float4 *>(norms[q])[d4];
        reinterpret_cast<device bfloat4 *>(outputs[q] + ulong(row) * hidden)[d4] =
            bfloat4((cached[q][it] * shared.output_inverse[q]) * n4);
      }
    }
    return;
  }
  for (uint d = tid; d < hidden; d += kRowThreads) {
    float o[MaxQueries];
    for (uint q = 0; q < MaxQueries; ++q) o[q] = 0.0f;
    for (uint s = 0; s < states; ++s) {
      const float x = mix.state(s, d) * shared.inverse[s];
      for (uint q = 0; q < MaxQueries; ++q)
        if (q < queries) o[q] += shared.weights[q * kRowStates + s] * x;
    }
    for (uint q = 0; q < MaxQueries; ++q)
      if (q < queries) squares[q] += o[q] * o[q];
  }
  for (uint q = 0; q < queries; ++q) {
    const float sum = simd_sum(squares[q]);
    if (lane == 0) shared.partials[(kRowStates + kRowQueries * kRowStates + q) * kRowSimdgroups + sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < queries) {
    float total = 0.0f;
    for (uint g = 0; g < kRowSimdgroups; ++g)
      total += shared.partials[(kRowStates + kRowQueries * kRowStates + tid) * kRowSimdgroups + g];
    shared.output_inverse[tid] = rsqrt(total / hidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = tid; d < hidden; d += kRowThreads) {
    float o[MaxQueries];
    for (uint q = 0; q < MaxQueries; ++q) o[q] = 0.0f;
    for (uint s = 0; s < states; ++s) {
      const float x = mix.state(s, d) * shared.inverse[s];
      for (uint q = 0; q < MaxQueries; ++q)
        if (q < queries) o[q] += shared.weights[q * kRowStates + s] * x;
    }
    for (uint q = 0; q < MaxQueries; ++q)
      if (q < queries)
        outputs[q][ulong(row) * hidden + d] = bfloat((o[q] * shared.output_inverse[q]) * norms[q][d]);
  }
}

// Each query's output of each of the dispatch's mixes as fp32 rows
// [rows][queries][hidden], mix m's into output m, and with mixes.normalized
// each through the message gates' input normalization into normalized m: the
// message gates' inputs and the loop's messages. Grid: (rows, mixes).
// Without a second mix its slots bind the first's, and without normalized
// outputs those slots the outputs.
template <class Current, uint MaxQueries = kRowQueries>
kernel void block_residual_mix_rows(device const bfloat *stack0 [[buffer(0)]],
                                    device const Current *current0 [[buffer(1)]],
                                    device const float *queries0 [[buffer(2)]], device float *output0 [[buffer(3)]],
                                    device bfloat *normalized0 [[buffer(4)]], device const bfloat *stack1 [[buffer(5)]],
                                    device const Current *current1 [[buffer(6)]],
                                    device const float *queries1 [[buffer(7)]], device float *output1 [[buffer(8)]],
                                    device bfloat *normalized1 [[buffer(9)]],
                                    constant BlockResidualMixesParams &mixes [[buffer(10)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRowShared shared;
  const uint row = group.x, m = group.y;
  if (m >= mixes.mixes) return;
  constant BlockResidualMixParams &p = mixes.mix[m];
  if (row >= p.rows) return;
  const BlockResidualMixRow<Current> mix{(m ? stack1 : stack0) + ulong(row) * p.hidden,
                                         (m ? current1 : current0) + ulong(row) * p.hidden, p.stack, p.stack_plane};
  mix_row_weights<Current, MaxQueries>(mix, m ? queries1 : queries0, p, tid, lane, sg, shared);
  mix_row_outputs<Current, MaxQueries>(mix, m ? output1 : output0, m ? normalized1 : normalized0, p,
                                       mixes.normalized != 0, row, tid, lane, sg, shared);
}

// Each query's output through its weighted RMS norm (F32 weights, as a GGUF
// stores its norms) into its own bf16 rows: the input of the projections
// after the mix, which prepare their own tables, as after the
// hyper-connection mix (shared/hyper_connection.metal). Unused norm and
// output slots bind the first. Grid: rows.
template <class Current, uint MaxQueries = kRowNorms>
kernel void block_residual_mix_norm_rows(device const bfloat *stack [[buffer(0)]],
                                         device const Current *current [[buffer(1)]],
                                         device const float *queries [[buffer(2)]],
                                         device const float *norm0 [[buffer(3)]],
                                         device const float *norm1 [[buffer(4)]],
                                         device const float *norm2 [[buffer(5)]],
                                         device bfloat *output0 [[buffer(6)]], device bfloat *output1 [[buffer(7)]],
                                         device bfloat *output2 [[buffer(8)]],
                                         constant BlockResidualMixesParams &mixes [[buffer(9)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRowShared shared;
  constant BlockResidualMixParams &p = mixes.mix[0];
  if (row >= p.rows) return;
  const BlockResidualMixRow<Current> mix{stack + ulong(row) * p.hidden, current + ulong(row) * p.hidden, p.stack,
                                  p.stack_plane};
  mix_row_weights<Current, MaxQueries>(mix, queries, p, tid, lane, sg, shared);
  mix_row_norm_outputs<Current, MaxQueries>(mix, norm0, norm1, norm2, output0, output1, output2, p, row, tid, lane, sg,
                                            shared);
}

// The instances: bf16 current rows (a layer's input), and fp32 (_f32, the
// residual inside a layer).
#define BLOCK_RESIDUAL_MIX_ROW_INSTANCES(Current, suffix)                                                      \
  using MixRowKernel##Current =                                                                                 \
      void(device const bfloat *, device const Current *, device const float *, device float *, device bfloat *, \
           device const bfloat *, device const Current *, device const float *, device float *, device bfloat *, \
           constant BlockResidualMixesParams &, uint2, uint, uint, uint);                                      \
  using MixNormRowKernel##Current =                                                                             \
      void(device const bfloat *, device const Current *, device const float *, device const float *,         \
           device const float *, device const float *, device bfloat *, device bfloat *, device bfloat *,      \
           constant BlockResidualMixesParams &, uint, uint, uint, uint);                                       \
  template [[host_name("block_residual_mix_rows" suffix)]] kernel MixRowKernel##Current                        \
      block_residual_mix_rows<Current, kRowQueries>;                                                            \
  template [[host_name("block_residual_mix_rows_q1" suffix)]] kernel MixRowKernel##Current                     \
      block_residual_mix_rows<Current, 1>;                                                                      \
  template [[host_name("block_residual_mix_norm_rows" suffix)]] kernel MixNormRowKernel##Current               \
      block_residual_mix_norm_rows<Current, kRowNorms>;                                                         \
  template [[host_name("block_residual_mix_norm_rows_q1" suffix)]] kernel MixNormRowKernel##Current            \
      block_residual_mix_norm_rows<Current, 1>;
BLOCK_RESIDUAL_MIX_ROW_INSTANCES(bfloat, "")
BLOCK_RESIDUAL_MIX_ROW_INSTANCES(float, "_f32")
#undef BLOCK_RESIDUAL_MIX_ROW_INSTANCES
