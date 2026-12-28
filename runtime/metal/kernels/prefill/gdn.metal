#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/int8_activations.h"

constant constexpr uint GdnScanStage = 8;

// Carries some rows of a value head's state through the chunk, token by token: S = d S; m = S k; S += k (v - m) beta;
// o = S q, k and q being the held key and query times their lengths. Tokens are staged in threadgroup memory, so that
// the dependent chain never reads device memory.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void gdn_scan_prefill_phase(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device const float *decay, device const bfloat *beta,
    device const State *state_in, device State *state_out,
    device bfloat *output, uint tokens, threadgroup bfloat *keys,
    threadgroup bfloat *queries, threadgroup bfloat *values,
    threadgroup bfloat *outputs, threadgroup float4 *gates, uint group,
    uint thread_index, uint lane, uint simd_group) {
  constexpr uint Columns = 16;
  constexpr uint LanesPerRow = HeadDim / Columns;
  constexpr uint RowsPerLane = 2;
  constexpr uint Rows = SPLASH_GDN_SCAN_STATE_ROWS;
  constexpr uint Threads = SPLASH_GDN_SCAN_THREADS;
  constexpr uint Stage = GdnScanStage;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint GroupsPerHead = HeadDim / Rows;
  static_assert(Rows == (Threads / 32) * (32 / LanesPerRow) * RowsPerLane,
                "the simdgroups of a threadgroup cover its state rows");
  static_assert(Stage * HeadDim == Threads * 16,
                "every thread stages sixteen keys and sixteen queries");
  static_assert(Stage * Rows == 32 * 4,
                "the first simdgroup stages a stage's values and stores its "
                "outputs");

  const uint value_head = group / GroupsPerHead;
  const uint key_head = value_head / HeadsPerKey;
  const uint row_base = (group % GroupsPerHead) * Rows;
  const auto row = [&](uint r) {
    return (simd_group * RowsPerLane + r) * (32 / LanesPerRow) +
           lane / LanesPerRow;
  };
  const uint column = (lane % LanesPerRow) * Columns;
  const auto state_base = [&](uint r) {
    return (ulong(value_head) * HeadDim + row_base + row(r)) * HeadDim + column;
  };

  float4 state[RowsPerLane][Columns / 4];
  for (uint r = 0; r < RowsPerLane; ++r) {
    for (uint c = 0; c < Columns / 4; ++c) {
      state[r][c] = float4(reinterpret_cast<device const vec<State, 4> *>(
          state_in + state_base(r))[c]);
    }
  }

  uint4 key_fetch[2] = {}, query_fetch[2] = {};
  bfloat4 value_fetch = {};
  float4 gate_fetch = 0.0f;
  // Registers for tokens past the chunk keep their old values; the compute loop never reads those slots.
  auto fetch = [&](uint start) {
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
      const uint element = thread_index * 4;
      const uint token = start + element / Rows;
      if (token < tokens) {
        const ulong base = (ulong(token) * ValueHeads + value_head) * HeadDim +
                           row_base + element % Rows;
        value_fetch = *reinterpret_cast<device const bfloat4 *>(v + base);
      }
    }
    if (thread_index < Stage && start + thread_index < tokens) {
      const uint token = start + thread_index;
      device const float *gate = decay + token * gdn_gate_values(KeyHeads, ValueHeads), *length = gate + ValueHeads;
      gate_fetch = float4(gate[value_head], float(beta[token * ValueHeads + value_head]), length[key_head],
                          length[KeyHeads + key_head]);
    }
  };
  auto stage = [&]() {
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      *reinterpret_cast<threadgroup uint4 *>(keys + element) = key_fetch[n];
      *reinterpret_cast<threadgroup uint4 *>(queries + element) = query_fetch[n];
    }
    if (thread_index < 32) {
      *reinterpret_cast<threadgroup bfloat4 *>(values + thread_index * 4) =
          value_fetch;
    }
    if (thread_index < Stage) {
      gates[thread_index] = gate_fetch;
    }
  };

  fetch(0);
  stage();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint start = 0; start < tokens; start += Stage) {
    const bool more = start + Stage < tokens;
    if (more)
      fetch(start + Stage);
    const uint count = min(Stage, tokens - start);
    for (uint t = 0; t < count; ++t) {
      const float d = gates[t].x, key_length = gates[t].z, b = gates[t].y * key_length, query_length = gates[t].w;
      const threadgroup bfloat4 *key = reinterpret_cast<const threadgroup bfloat4 *>(
          keys + t * HeadDim + column);
      const threadgroup bfloat4 *query =
          reinterpret_cast<const threadgroup bfloat4 *>(queries + t * HeadDim +
                                                        column);
      float4 kv[Columns / 4];
      float4 partial[RowsPerLane] = {};
      for (uint c = 0; c < Columns / 4; ++c) {
        kv[c] = float4(key[c]);
        for (uint r = 0; r < RowsPerLane; ++r) {
          state[r][c] *= d;
          partial[r] = fma(state[r][c], kv[c], partial[r]);
        }
      }
      float memory[RowsPerLane], delta[RowsPerLane];
      for (uint r = 0; r < RowsPerLane; ++r)
        memory[r] = (partial[r].x + partial[r].y) + (partial[r].z + partial[r].w);
      for (uint s = 1; s < LanesPerRow; s <<= 1)
        for (uint r = 0; r < RowsPerLane; ++r)
          memory[r] += simd_shuffle_xor(memory[r], s);
      for (uint r = 0; r < RowsPerLane; ++r) {
        delta[r] = fma(-key_length, memory[r], float(values[t * Rows + row(r)])) * b;
        partial[r] = 0.0f;
      }
      for (uint c = 0; c < Columns / 4; ++c) {
        const float4 qv = float4(query[c]);
        for (uint r = 0; r < RowsPerLane; ++r) {
          state[r][c] = fma(kv[c], delta[r], state[r][c]);
          partial[r] = fma(state[r][c], qv, partial[r]);
        }
      }
      float result[RowsPerLane];
      for (uint r = 0; r < RowsPerLane; ++r)
        result[r] = (partial[r].x + partial[r].y) + (partial[r].z + partial[r].w);
      for (uint s = 1; s < LanesPerRow; s <<= 1)
        for (uint r = 0; r < RowsPerLane; ++r)
          result[r] += simd_shuffle_xor(result[r], s);
      if (lane % LanesPerRow == 0) {
        for (uint r = 0; r < RowsPerLane; ++r)
          outputs[t * Rows + row(r)] = bfloat(result[r] * query_length);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index < 32) {
      const uint element = thread_index * 4;
      const uint token = start + element / Rows;
      if (token < tokens) {
        const ulong base = (ulong(token) * ValueHeads + value_head) * HeadDim +
                           row_base + element % Rows;
        *reinterpret_cast<device bfloat4 *>(output + base) =
            *reinterpret_cast<threadgroup const bfloat4 *>(outputs + element);
      }
    }
    if (more) {
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint r = 0; r < RowsPerLane; ++r) {
    for (uint c = 0; c < Columns / 4; ++c) {
      reinterpret_cast<device vec<State, 4> *>(state_out + state_base(r))[c] =
          vec<State, 4>(state[r][c]);
    }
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
    alignas(16) threadgroup bfloat keys[GdnScanStage * HeadDim];              \
    alignas(16) threadgroup bfloat queries[GdnScanStage * HeadDim];           \
    alignas(16) threadgroup bfloat values[GdnScanStage * SPLASH_GDN_SCAN_STATE_ROWS]; \
    alignas(16) threadgroup bfloat outputs[GdnScanStage * SPLASH_GDN_SCAN_STATE_ROWS]; \
    threadgroup float4 gates[GdnScanStage];                                   \
    gdn_scan_prefill_phase<KeyHeads, ValueHeads, HeadDim, State>(             \
        q, k, v, decay, beta, state_in, state_out, output, params.tokens,     \
        keys, queries, values, outputs, gates, group, thread_index, lane,     \
        simd_group);                                                          \
  }
// Each head layout's scan over an fp32 state and, as ..._bf16_state, a bf16 one.
#define GDN_SCAN_PREFILL_ENTRY(Suffix, KeyHeads, ValueHeads)                   \
  GDN_SCAN_PREFILL_KERNEL(prefill_gdn_scan##Suffix, KeyHeads, ValueHeads, 128, \
                          float)                                              \
  GDN_SCAN_PREFILL_KERNEL(prefill_gdn_scan##Suffix##_bf16_state, KeyHeads,     \
                          ValueHeads, 128, bfloat)

SPLASH_GDN_HEAD_LAYOUTS(GDN_SCAN_PREFILL_ENTRY)
#undef GDN_SCAN_PREFILL_ENTRY
#undef GDN_SCAN_PREFILL_KERNEL

// Prepares one token of one key head; the first token also writes the convolution carry.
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

  const GdnConvRows rows{conv_state_in, packed, ConvDim, PackedWidth, params.tokens};
  const GdnConvTaps taps = rows.taps(token);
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
    reductions[0] = gdn_qk_scale(reductions[0] + reductions[1] + reductions[2] + reductions[3], true);
    reductions[4] = gdn_qk_scale(reductions[4] + reductions[5] + reductions[6] + reductions[7], false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const GdnLength query_length = reductions[0], key_length = reductions[4];
  const ulong at = ulong(token) * KeyWidth + query_channel;
  q[at] = bfloat(query * query_length.power);
  k[at] = bfloat(key * key_length.power);
  device float *gate = decay + token * gdn_gate_values(KeyHeads, ValueHeads);
  if (thread_index == 0) {
    gate[ValueHeads + key_head] = key_length.rest;
    gate[ValueHeads + KeyHeads + key_head] = query_length.rest;
  }
  for (uint head = 0; head < HeadsPerKey; ++head) {
    const uint channel = value_channel + head * HeadDim;
    v[ulong(token) * ValueWidth + channel - 2 * KeyWidth] =
        gdn_conv_silu(taps, conv_weights, channel);
  }
  if (thread_index < HeadsPerKey) {
    const uint head = key_head * HeadsPerKey + thread_index;
    const GdnGates gates = gdn_gates(packed + token * PackedWidth, dt_bias,
                                     a_scale, BOffset, AOffset, head);
    beta[token * ValueHeads + head] = gates.beta;
    gate[head] = gates.decay;
  }
  if (token == 0) {
    for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row) {
      for (uint head = 0; head < HeadsPerKey + 2; ++head) {
        const uint channel = head == 0   ? query_channel
                             : head == 1 ? key_channel
                                         : value_channel + (head - 2) * HeadDim;
        conv_state_out[row * ConvDim + channel] = rows.at(params.tokens + row)[channel];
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

// Gates a prompt's rows. A simdgroup takes four output heads of a row, from `first` on, and hands write(x, row, first)
// a lane's four values of each.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth, class W, class Write>
inline void gdn_gate_phase(device const bfloat *recurrent, device const bfloat *packed, device const W *norm_weight,
                           constant GDNGatePrefillParams &params, uint group, ushort lane, ushort simd_group,
                           Write write) {
  constexpr uint Heads = kInt8TileSpans;
  static_assert(HeadDim == 128 && ValueHeads % Heads == 0, "a span is an output head");
  const uint task = group * SPLASH_GDN_GATE_HEADS + simd_group * Heads, row = task / ValueHeads,
             first = task % ValueHeads;
  if (row >= params.rows) return;
  const bool tiled = params.flags & GDN_TILED_HEADS, sigmoid_gate = params.flags & GDN_SIGMOID_GATE;
  bfloat4 x[Heads];
#pragma unroll
  for (uint h = 0; h < Heads; ++h) {
    const uint head = gdn_value_head<KeyHeads, ValueHeads>(first + h, tiled);
    device const bfloat *values = recurrent + (ulong(row) * ValueHeads + head) * HeadDim,
                        *gates = packed + ulong(row) * PackedWidth + ConvDim + head * HeadDim;
    x[h] = gdn_gated_norm(float4(bfloat4(values[lane], values[32 + lane], values[64 + lane], values[96 + lane])),
                          float4(reinterpret_cast<device const bfloat4 *>(values)[lane]),
                          float4(reinterpret_cast<device const vec<W, 4> *>(norm_weight)[lane]),
                          float4(reinterpret_cast<device const bfloat4 *>(gates)[lane]), sigmoid_gate);
  }
  write(x, row, first);
}

// The gate in bf16, in int8 row tiles (_codes), and in int8 64-group rows (_int8) for an output projection that alone
// reads its rows. W: the norm weights' stored type (float: a GGUF's F32 norms, _f32).
#define GDN_GATE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W)                           \
  kernel void Name(device const bfloat *recurrent [[buffer(0)]], device const bfloat *packed [[buffer(1)]],            \
                   device const W *norm_weight [[buffer(2)]], device bfloat *hidden [[buffer(3)]],                     \
                   constant GDNGatePrefillParams &params [[buffer(4)]],                                                \
                   uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],             \
                   ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                             \
    gdn_gate_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(                                               \
        recurrent, packed, norm_weight, params, group, lane, simd_group,                                               \
        [&](thread const bfloat4 (&x)[kInt8TileSpans], uint row, uint first) {                                         \
          device bfloat *heads = hidden + (ulong(row) * ValueHeads + first) * HeadDim;                                 \
          for (uint h = 0; h < kInt8TileSpans; ++h)                                                                    \
            reinterpret_cast<device bfloat4 *>(heads + h * HeadDim)[lane] = x[h];                                      \
        });                                                                                                            \
  }                                                                                                                    \
  kernel void Name##_codes(device const bfloat *recurrent [[buffer(0)]], device const bfloat *packed [[buffer(1)]],    \
                           device const W *norm_weight [[buffer(2)]], device uint *codes [[buffer(3)]],                \
                           device uint *scales [[buffer(4)]], constant GDNGateCodesParams &params [[buffer(5)]],       \
                           uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],     \
                           ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                     \
    const Int8TileRows rows{codes, scales, ValueHeads * HeadDim, params.storage_rows, params.scale_inputs};            \
    gdn_gate_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(                                               \
        recurrent, packed, norm_weight, params.gate, group, lane, simd_group,                                          \
        [&](thread const bfloat4 (&x)[kInt8TileSpans], uint row, uint first) {                                         \
          rows.write(x, params.first_row + row, first, lane);                                                          \
        });                                                                                                            \
  }                                                                                                                    \
  kernel void Name##_int8(device const bfloat *recurrent [[buffer(0)]], device const bfloat *packed [[buffer(1)]],     \
                          device const W *norm_weight [[buffer(2)]], device char *codes [[buffer(3)]],                 \
                          device float2 *scales [[buffer(4)]], constant GDNGateCodesParams &params [[buffer(5)]],      \
                          uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],      \
                          ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                      \
    static_assert(HeadDim == 2 * GGUF_PREFILL_INT8_GROUP, "each head holds two int8 groups");                          \
    threadgroup bfloat staged[SPLASH_GDN_GATE_HEADS / kInt8TileSpans][HeadDim];                                        \
    threadgroup bfloat *sg_buf = staged[simd_group];                                                                   \
    constexpr uint Width = ValueHeads * HeadDim;                                                                       \
    gdn_gate_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(                                               \
        recurrent, packed, norm_weight, params.gate, group, lane, simd_group,                                          \
        [&](thread const bfloat4 (&x)[kInt8TileSpans], uint row, uint first) {                                         \
          const uint r = params.first_row + row;                                                                       \
          for (uint h = 0; h < kInt8TileSpans; ++h) {                                                                  \
            reinterpret_cast<threadgroup bfloat4 *>(sg_buf)[lane] = x[h];                                              \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                                             \
            const uint g = (first + h) * 2 + lane / 16;                                                                \
            const ulong group_off = ulong(r) * Width + g * GGUF_PREFILL_INT8_GROUP;                                    \
            threadgroup const bfloat *src = sg_buf + (lane / 16) * GGUF_PREFILL_INT8_GROUP;                            \
            Int8Rows::write([src](uint i) { return src[i]; }, true,                                                    \
                            reinterpret_cast<device uint *>(codes + group_off),                                        \
                            reinterpret_cast<device uint2 *>(scales) + ulong(g) * params.storage_rows + r, lane);      \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                                             \
          }                                                                                                            \
        });                                                                                                            \
  }

GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate, 16, 48, 128, 10240, 16640, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_f32, 16, 48, 128, 10240, 16640, float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32_f32, 16, 32, 128, 8192, 12544,
                       float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64_f32, 16, 64, 128, 12288, 20736,
                       float)
// Qwen3.8-Flash-Next's norms load as F32 from its GGUFs and its MLX images.
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_GATE_PREFILL_ENTRY
