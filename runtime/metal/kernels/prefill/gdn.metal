#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/rms_inverse.h"

constant constexpr uint GdnScanBlock = 8;

// One threadgroup carries SPLASH_GDN_SCAN_STATE_ROWS rows of a value head's
// 128 x 128 recurrent state through the whole chunk in fp32, token by token:
// S = d S; m = S k; S += k (v - m) beta; o = S q. State is the stored
// element: float, or bfloat, widened as it is loaded and rounded to nearest
// even as it is stored at the chunk's end. Each lane owns sixteen key columns
// of TWO state rows (eight lanes per row, three shuffle steps per dot
// product), reusing every staged key/query load and bfloat-to-float conversion
// across both rows while overlapping their shuffle reductions for 2x ILP.
// Blocks of GdnScanBlock tokens of q, k, v (staged as bfloat to keep
// threadgroup memory under 5 KiB), decay and beta are staged in threadgroup
// memory while the following block is prefetched into registers.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void gdn_scan_prefill_phase(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device const float *decay, device const bfloat *beta,
    device const State *state_in, device State *state_out,
    device bfloat *output, uint tokens, threadgroup bfloat *keys,
    threadgroup bfloat *queries, threadgroup bfloat *values,
    threadgroup bfloat *out_buf, threadgroup float *gates, uint group,
    uint thread_index, uint lane, uint simd_group) {
  constexpr uint Columns = 16;
  constexpr uint LanesPerRow = HeadDim / Columns;
  constexpr uint RowsPerLane = 2;
  constexpr uint Rows = SPLASH_GDN_SCAN_STATE_ROWS;
  constexpr uint Threads = SPLASH_GDN_SCAN_THREADS;
  constexpr uint Block = GdnScanBlock;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint GroupsPerHead = HeadDim / Rows;
  static_assert(Rows == (Threads / 32) * (32 / LanesPerRow) * RowsPerLane,
                "the simdgroups of a threadgroup cover its state rows");
  static_assert(Block * HeadDim == Threads * 16,
                "every thread stages sixteen keys and sixteen queries");
  static_assert(Block * Rows == 32 * 4,
                "the first simdgroup stages the value and output blocks");

  const uint value_head = group / GroupsPerHead;
  const uint key_head = value_head / HeadsPerKey;
  const uint row_base = (group % GroupsPerHead) * Rows;
  const uint rows_per_sg = (32 / LanesPerRow) * RowsPerLane;
  const uint row0 = simd_group * rows_per_sg + lane / LanesPerRow;
  const uint row1 = row0 + (32 / LanesPerRow);
  const uint column = (lane % LanesPerRow) * Columns;
  const ulong state_base0 =
      (ulong(value_head) * HeadDim + row_base + row0) * HeadDim + column;
  const ulong state_base1 =
      (ulong(value_head) * HeadDim + row_base + row1) * HeadDim + column;

  float4 state0[Columns / 4];
  float4 state1[Columns / 4];
#pragma unroll
  for (uint c = 0; c < Columns / 4; ++c) {
    state0[c] = float4(
        reinterpret_cast<device const vec<State, 4> *>(state_in + state_base0)[c]);
    state1[c] = float4(
        reinterpret_cast<device const vec<State, 4> *>(state_in + state_base1)[c]);
  }

  uint4 key_fetch[2] = {}, query_fetch[2] = {};
  bfloat4 value_fetch = {};
  float decay_fetch = 0.0f, beta_fetch = 0.0f;
  // Registers for tokens at or past `tokens` keep their previous values and
  // are staged as they are: the compute loop stops at the chunk's token
  // count, so those slots are never read, and zeroing them would only add
  // instructions to the per-token chain.
  auto fetch = [&](uint start) {
#pragma unroll
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      const uint token = start + element / HeadDim;
      if (token < tokens) {
        const ulong base =
            (ulong(token) * KeyHeads + key_head) * HeadDim + element % HeadDim;
        key_fetch[n] = *reinterpret_cast<device const uint4 *>(k + base);
        query_fetch[n] = *reinterpret_cast<device const uint4 *>(q + base);
      }
    }
    if (thread_index < 32) {
      const uint ve = thread_index * 4;
      const uint vtoken = start + ve / Rows;
      if (vtoken < tokens) {
        const ulong base = (ulong(vtoken) * ValueHeads + value_head) * HeadDim +
                           row_base + ve % Rows;
        value_fetch = *reinterpret_cast<device const bfloat4 *>(v + base);
      }
    }
    if (thread_index < Block && start + thread_index < tokens) {
      const uint gate = (start + thread_index) * ValueHeads + value_head;
      decay_fetch = decay[gate];
      beta_fetch = float(beta[gate]);
    }
  };
  auto stage = [&]() {
#pragma unroll
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      *reinterpret_cast<threadgroup uint4 *>(keys + element) = key_fetch[n];
      *reinterpret_cast<threadgroup uint4 *>(queries + element) = query_fetch[n];
    }
    if (thread_index < 32) {
      *reinterpret_cast<threadgroup bfloat4 *>(values + thread_index * 4) =
          value_fetch;
    }
    if (thread_index < Block) {
      gates[thread_index] = decay_fetch;
      gates[Block + thread_index] = beta_fetch;
    }
  };

  fetch(0);
  stage();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint start = 0; start < tokens; start += Block) {
    const bool more = start + Block < tokens;
    if (more)
      fetch(start + Block);
    const uint count = min(Block, tokens - start);
    for (uint t = 0; t < count; ++t) {
      const float d = gates[t], b = gates[Block + t];
      const threadgroup bfloat4 *key_ptr =
          reinterpret_cast<const threadgroup bfloat4 *>(keys + t * HeadDim + column);
      const threadgroup bfloat4 *query_ptr =
          reinterpret_cast<const threadgroup bfloat4 *>(queries + t * HeadDim + column);
      float4 kv[Columns / 4];
      float4 p0 = 0.0f, p1 = 0.0f;
#pragma unroll
      for (uint c = 0; c < Columns / 4; ++c) {
        kv[c] = float4(key_ptr[c]);
        state0[c] *= d;
        state1[c] *= d;
        p0 = fma(state0[c], kv[c], p0);
        p1 = fma(state1[c], kv[c], p1);
      }
      float m0 = (p0.x + p0.y) + (p0.z + p0.w);
      float m1 = (p1.x + p1.y) + (p1.z + p1.w);
#pragma unroll
      for (uint s = 1; s < LanesPerRow; s <<= 1) {
        m0 += simd_shuffle_xor(m0, s);
        m1 += simd_shuffle_xor(m1, s);
      }
      const float delta0 = (float(values[t * Rows + row0]) - m0) * b;
      const float delta1 = (float(values[t * Rows + row1]) - m1) * b;
      p0 = 0.0f;
      p1 = 0.0f;
#pragma unroll
      for (uint c = 0; c < Columns / 4; ++c) {
        const float4 qv = float4(query_ptr[c]);
        state0[c] = fma(kv[c], delta0, state0[c]);
        state1[c] = fma(kv[c], delta1, state1[c]);
        p0 = fma(state0[c], qv, p0);
        p1 = fma(state1[c], qv, p1);
      }
      float r0 = (p0.x + p0.y) + (p0.z + p0.w);
      float r1 = (p1.x + p1.y) + (p1.z + p1.w);
#pragma unroll
      for (uint s = 1; s < LanesPerRow; s <<= 1) {
        r0 += simd_shuffle_xor(r0, s);
        r1 += simd_shuffle_xor(r1, s);
      }
      if (lane % LanesPerRow == 0) {
        out_buf[t * Rows + row0] = bfloat(r0);
        out_buf[t * Rows + row1] = bfloat(r1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index < 32) {
      const uint oe = thread_index * 4;
      const uint otoken = start + oe / Rows;
      if (otoken < tokens) {
        const ulong base = (ulong(otoken) * ValueHeads + value_head) * HeadDim +
                           row_base + oe % Rows;
        *reinterpret_cast<device bfloat4 *>(output + base) =
            *reinterpret_cast<threadgroup const bfloat4 *>(out_buf + oe);
      }
    }
    if (more) {
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#pragma unroll
  for (uint c = 0; c < Columns / 4; ++c) {
    reinterpret_cast<device vec<State, 4> *>(state_out + state_base0)[c] =
        vec<State, 4>(state0[c]);
    reinterpret_cast<device vec<State, 4> *>(state_out + state_base1)[c] =
        vec<State, 4>(state1[c]);
  }
}

#define GDN_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, State)    \
  kernel void Name(                                                           \
      device const bfloat *q [[buffer(0)]],                                   \
      device const bfloat *k [[buffer(1)]],                                   \
      device const bfloat *v [[buffer(2)]],                                   \
      device const float *decay [[buffer(3)]],                                \
      device const bfloat *beta [[buffer(4)]],                                \
      device const State *state_in [[buffer(5)]],                             \
      device State *state_out [[buffer(6)]],                                  \
      device bfloat *output [[buffer(7)]],                                    \
      constant GDNPrefillParams &params [[buffer(8)]],                        \
      uint group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    alignas(16) threadgroup bfloat keys[GdnScanBlock * HeadDim];              \
    alignas(16) threadgroup bfloat queries[GdnScanBlock * HeadDim];           \
    alignas(16) threadgroup bfloat values[GdnScanBlock * SPLASH_GDN_SCAN_STATE_ROWS]; \
    alignas(16) threadgroup bfloat out_buf[GdnScanBlock * SPLASH_GDN_SCAN_STATE_ROWS]; \
    threadgroup float gates[2 * GdnScanBlock];                                \
    gdn_scan_prefill_phase<KeyHeads, ValueHeads, HeadDim, State>(             \
        q, k, v, decay, beta, state_in, state_out, output, params.tokens,     \
        keys, queries, values, out_buf, gates, group, thread_index, lane,     \
        simd_group);                                                          \
  }
// Each geometry's scan over an fp32 state and, as Name_bf16_state, a bf16 one.
#define GDN_SCAN_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)            \
  GDN_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)          \
  GDN_SCAN_PREFILL_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim,    \
                          bfloat)

GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan, 16, 48, 128)
GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan_vh32, 16, 32, 128)
GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan_vh64, 16, 64, 128)
#undef GDN_SCAN_PREFILL_ENTRY
#undef GDN_SCAN_PREFILL_KERNEL

// Prepares one token of one key head: causal convolution, SiLU, q/k RMS
// normalization, value-head gates and (from the first token) convolution carry.
// Round q/k to bf16 before applying the 1/128 and 1/sqrt(128) scales.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth>
inline void gdn_prepare_prefill_phase(
    device const bfloat *packed, device const bfloat *conv_weights,
    device const bfloat *conv_state_in, device bfloat *conv_state_out,
    device bfloat *q, device bfloat *k, device bfloat *v,
    device const float *a_scale, device const bfloat *dt_bias,
    device float *decay, device bfloat *beta,
    constant GDNPrefillParams &params, threadgroup float *reductions,
    uint task, uint thread_index, uint lane, uint simd_group) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint AOffset = BOffset + ValueHeads;
  static_assert(HeadDim == 4 * 32, "one simdgroup per 32 head dimensions");
  const uint token = task / KeyHeads;
  const uint key_head = task % KeyHeads;
  const uint query_channel = key_head * HeadDim + thread_index;
  const uint key_channel = KeyWidth + query_channel;
  const uint value_channel =
      2 * KeyWidth + key_head * HeadsPerKey * HeadDim + thread_index;

  const GdnConvTaps taps = gdn_conv_taps(
      packed, PackedWidth, gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, 0), token);
  const float query = float(gdn_conv_silu(taps, conv_weights, query_channel));
  const float key = float(gdn_conv_silu(taps, conv_weights, key_channel));
  const float query_sum = simd_sum(query * query);
  const float key_sum = simd_sum(key * key);
  if (lane == 0) {
    reductions[simd_group] = query_sum;
    reductions[4 + simd_group] = key_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    reductions[0] =
        rsqrt((reductions[0] + reductions[1] + reductions[2] + reductions[3]) /
                  HeadDim +
              kRmsEpsilon);
    reductions[4] =
        rsqrt((reductions[4] + reductions[5] + reductions[6] + reductions[7]) /
                  HeadDim +
              kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong key_row = ulong(token) * KeyWidth;
  q[key_row + query_channel] =
      bfloat(float(bfloat(query * reductions[0])) * 0.0078125f);
  k[key_row + query_channel] =
      bfloat(float(bfloat(key * reductions[4])) * 0.08838834765f);
  for (uint head = 0; head < HeadsPerKey; ++head) {
    const uint channel = value_channel + head * HeadDim;
    v[ulong(token) * ValueWidth + channel - 2 * KeyWidth] =
        gdn_conv_silu(taps, conv_weights, channel);
  }
  if (thread_index < HeadsPerKey) {
    const uint head = key_head * HeadsPerKey + thread_index;
    const uint gate = token * ValueHeads + head;
    const GdnGates gates = gdn_gates(packed + token * PackedWidth, dt_bias,
                                     a_scale, BOffset, AOffset, head);
    beta[gate] = gates.beta;
    decay[gate] = gates.decay;
  }
  if (token == 0) {
    const GdnConvHistory carry =
        gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, params.tokens);
    for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row) {
      for (uint head = 0; head < HeadsPerKey + 2; ++head) {
        const uint channel = head == 0   ? query_channel
                             : head == 1 ? key_channel
                                         : value_channel + (head - 2) * HeadDim;
        conv_state_out[row * ConvDim + channel] = carry.at(row, channel);
      }
    }
  }
}

#define GDN_PREPARE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim,        \
                                  ConvDim, PackedWidth)                       \
  kernel void Name(                                                           \
      device const bfloat *packed [[buffer(0)]],                              \
      device const bfloat *conv_weights [[buffer(1)]],                        \
      device const bfloat *conv_state_in [[buffer(2)]],                       \
      device bfloat *conv_state_out [[buffer(3)]],                            \
      device bfloat *q [[buffer(4)]], device bfloat *k [[buffer(5)]],         \
      device bfloat *v [[buffer(6)]],                                         \
      device const float *a_scale [[buffer(7)]],                              \
      device const bfloat *dt_bias [[buffer(8)]],                             \
      device float *decay [[buffer(9)]], device bfloat *beta [[buffer(10)]],  \
      constant GDNPrefillParams &params [[buffer(11)]],                       \
      uint task [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[8];                                          \
    gdn_prepare_prefill_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,         \
                              PackedWidth>(                                   \
        packed, conv_weights, conv_state_in, conv_state_out, q, k, v, a_scale,\
        dt_bias, decay, beta, params, reductions, task, thread_index, lane,   \
        simd_group);                                                          \
  }

GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare, 16, 48, 128, 10240, 16640)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh32, 16, 32, 128, 8192, 12544)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh64, 16, 64, 128, 12288, 20736)
// Qwen3.8-Flash-Next packs the 48-head rows to 16512 columns.
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_p16512, 16, 48, 128, 10240, 16512)
#undef GDN_PREPARE_PREFILL_ENTRY

// W: the norm weights' stored type (float: a GGUF's F32 norms, _f32).
#define GDN_GATE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,  \
                               PackedWidth, W)                                \
  kernel void Name(                                                           \
      device const bfloat *recurrent [[buffer(0)]],                           \
      device const bfloat *packed [[buffer(1)]],                              \
      device const W *norm_weight [[buffer(2)]],                              \
      device bfloat *hidden [[buffer(3)]],                                    \
      constant GDNGatePrefillParams &params [[buffer(4)]],                    \
      uint task [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[4];                                          \
    gdn_gate_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(      \
        recurrent, packed, norm_weight, hidden, task,                         \
        (params.flags & GDN_TILED_HEADS) != 0, reductions, thread_index,      \
        lane, simd_group, (params.flags & GDN_SIGMOID_GATE) != 0);            \
  }

GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate, 16, 48, 128, 10240, 16640, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_f32, 16, 48, 128, 10240, 16640, float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32_f32, 16, 32, 128, 8192, 12544,
                       float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64_f32, 16, 64, 128, 12288, 20736,
                       float)
// Qwen3.8-Flash-Next's norms load as F32 from its GGUFs and its MLX images
// (model/SafetensorsImage.hpp float32Norms).
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_GATE_PREFILL_ENTRY
