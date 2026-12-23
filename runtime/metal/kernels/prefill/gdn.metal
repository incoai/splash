#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/rms_inverse.h"

constant constexpr uint GdnScanStage = 8;

// One threadgroup carries SPLASH_GDN_SCAN_STATE_ROWS rows of a value head's
// 128 x 128 recurrent state through the whole chunk in fp32, token by token:
// S = d S; m = S k; S += k (v - m) beta; o = S q. State is the stored
// element: float, or bfloat, widened as it is loaded and rounded to nearest
// even as it is stored at the chunk's end. A lane owns sixteen key columns of
// two rows, so eight lanes share a row and each key-dimension dot product
// costs three shuffle steps; a simdgroup covers eight rows. A lane's two rows
// advance together to overlap their reductions and share each key and query
// it widens: against one row a lane, which takes twice the threads and
// threadgroup memory, that took 3% less scan time over the 35B's 8192-token
// prefill on an M5 Max, when this scan ran whole prompts. It now scans only
// the runs that do not go in blocks (GdnPrefillPlan::inBlocks), those shorter
// than the plan's block rows and those whose rows cannot hold their blocks'
// solutions, and has not been timed on them. The q, k, v, decay and beta of
// GdnScanStage tokens at a time are staged in threadgroup memory while the
// next stage's are prefetched into registers, so the dependent per-token
// chain reads only threadgroup memory. A stage's output rows are staged there
// too, and the first simdgroup stores them, four to a lane, after the stage.
// The math is the decode recurrence; only the summation order of the dot
// products differs from its per-lane form.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void gdn_scan_prefill_phase(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device const float *decay, device const bfloat *beta,
    device const State *state_in, device State *state_out,
    device bfloat *output, uint tokens, threadgroup bfloat *keys,
    threadgroup bfloat *queries, threadgroup bfloat *values,
    threadgroup bfloat *outputs, threadgroup float *gates, uint group,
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
  float decay_fetch = 0.0f, beta_fetch = 0.0f;
  // Registers for tokens at or past `tokens` keep their previous values and
  // are staged as they are: the compute loop stops at the chunk's token
  // count, so those slots are never read, and zeroing them would only add
  // instructions to the per-token chain.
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
      const uint gate = (start + thread_index) * ValueHeads + value_head;
      decay_fetch = decay[gate];
      beta_fetch = float(beta[gate]);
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
      gates[thread_index] = decay_fetch;
      gates[Stage + thread_index] = beta_fetch;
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
      const float d = gates[t], b = gates[Stage + t];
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
        delta[r] = (float(values[t * Rows + row(r)]) - memory[r]) * b;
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
          outputs[t * Rows + row(r)] = bfloat(result[r]);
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
    threadgroup float gates[2 * GdnScanStage];                                \
    gdn_scan_prefill_phase<KeyHeads, ValueHeads, HeadDim, State>(             \
        q, k, v, decay, beta, state_in, state_out, output, params.tokens,     \
        keys, queries, values, outputs, gates, group, thread_index, lane,     \
        simd_group);                                                          \
  }
// Each head layout's scan (SPLASH_GDN_HEAD_LAYOUTS) over an fp32 state and,
// as ..._bf16_state, a bf16 one.
#define GDN_SCAN_PREFILL_ENTRY(Suffix, KeyHeads, ValueHeads)                   \
  GDN_SCAN_PREFILL_KERNEL(prefill_gdn_scan##Suffix, KeyHeads, ValueHeads, 128, \
                          float)                                              \
  GDN_SCAN_PREFILL_KERNEL(prefill_gdn_scan##Suffix##_bf16_state, KeyHeads,     \
                          ValueHeads, 128, bfloat)

SPLASH_GDN_HEAD_LAYOUTS(GDN_SCAN_PREFILL_ENTRY)
#undef GDN_SCAN_PREFILL_ENTRY
#undef GDN_SCAN_PREFILL_KERNEL

// The simdgroups of the prepare's and the gate's threadgroups, which hold a
// token's row: each takes every fourth head in turn, dimensions 32g + lane, and
// adds a head's four partial sums in channel order, so that no threads meet. A
// threadgroup a head, 65,536 of them a 2,048-row chunk, took its launches' time:
// the gate ran at a quarter of DRAM's rate on an 80-core M3 Ultra.
constant constexpr uint kRowSimdgroups = 4;

// Prepares one token: causal convolution, SiLU, q/k RMS normalization,
// value-head gates and (from the first token) convolution carry.
// Round q/k to bf16 before applying the 1/128 and 1/sqrt(128) scales. They go
// to their rows, or for a scan in blocks to its blocks (GDNPrefillParams).
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth>
inline void gdn_prepare_prefill_phase(
    device const bfloat *packed, device const bfloat *conv_weights,
    device const bfloat *conv_state_in, device bfloat *conv_state_out,
    device bfloat *q, device bfloat *k, device bfloat *v,
    device const float *a_scale, device const bfloat *dt_bias,
    device float *decay, device bfloat *beta,
    constant GDNPrefillParams &params, uint token, uint lane, uint simd_group) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint AOffset = BOffset + ValueHeads;
  constexpr uint Groups = HeadDim / 32;
  const GdnConvTaps taps = gdn_conv_taps(
      packed, PackedWidth, gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, 0), token);
  for (uint key_head = simd_group; key_head < KeyHeads; key_head += kRowSimdgroups) {
    const uint query_channel = key_head * HeadDim + lane;
    const uint key_channel = KeyWidth + query_channel;
    const uint value_channel = 2 * KeyWidth + key_head * HeadsPerKey * HeadDim + lane;
    float query[Groups], key[Groups];
    for (uint g = 0; g < Groups; ++g) {
      query[g] = float(gdn_conv_silu(taps, conv_weights, query_channel + 32 * g));
      key[g] = float(gdn_conv_silu(taps, conv_weights, key_channel + 32 * g));
    }
    float query_sum = 0.0f, key_sum = 0.0f;
    for (uint g = 0; g < Groups; ++g) {
      query_sum += simd_sum(query[g] * query[g]);
      key_sum += simd_sum(key[g] * key[g]);
    }
    const float query_scale = rsqrt(query_sum / HeadDim + kRmsEpsilon);
    const float key_scale = rsqrt(key_sum / HeadDim + kRmsEpsilon);
    device bfloat *query_row = q + ulong(token) * KeyWidth + query_channel,
                  *key_row = k + ulong(token) * KeyWidth + query_channel;
    if (params.key_blocks) {
      constexpr uint Rows = SPLASH_GDN_BLOCK_ROWS, Elements = 2 * Rows * HeadDim;
      static_assert(Elements * 2 == SPLASH_GDN_KEY_BLOCK_BYTES, "a key head's block of keys and queries");
      const uint block = token / Rows;
      device bfloat *rows = block == (params.tokens - 1) / Rows ? q : k + ulong(block) * KeyHeads * Elements;
      key_row = rows + key_head * Elements + token % Rows * HeadDim + lane;
      query_row = key_row + Rows * HeadDim;
    }
    for (uint g = 0; g < Groups; ++g) {
      query_row[32 * g] = bfloat(float(bfloat(query[g] * query_scale)) * 0.0078125f);
      key_row[32 * g] = bfloat(float(bfloat(key[g] * key_scale)) * 0.08838834765f);
    }
    for (uint channel = value_channel; channel < value_channel + HeadsPerKey * HeadDim; channel += 32)
      v[ulong(token) * ValueWidth + channel - 2 * KeyWidth] = gdn_conv_silu(taps, conv_weights, channel);
    if (lane < HeadsPerKey) {
      const uint head = key_head * HeadsPerKey + lane;
      const uint gate = token * ValueHeads + head;
      const GdnGates gates = gdn_gates(packed + token * PackedWidth, dt_bias, a_scale, BOffset, AOffset, head);
      beta[gate] = gates.beta;
      decay[gate] = gates.decay;
    }
    if (token == 0) {
      const GdnConvHistory carry = gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, params.tokens);
      for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row)
        for (uint head = 0; head < HeadsPerKey + 2; ++head)
          for (uint g = 0; g < Groups; ++g) {
            const uint channel = (head == 0   ? query_channel
                                  : head == 1 ? key_channel
                                              : value_channel + (head - 2) * HeadDim) + 32 * g;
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
      uint token [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    gdn_prepare_prefill_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,         \
                              PackedWidth>(                                   \
        packed, conv_weights, conv_state_in, conv_state_out, q, k, v, a_scale,\
        dt_bias, decay, beta, params, token, lane, simd_group);               \
  }

GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare, 16, 48, 128, 10240, 16640)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh32, 16, 32, 128, 8192, 12544)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh64, 16, 64, 128, 12288, 20736)
// Qwen3.8-Flash-Next packs the 48-head rows to 16512 columns.
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_p16512, 16, 48, 128, 10240, 16512)
#undef GDN_PREPARE_PREFILL_ENTRY


// Gated RMSNorm of one token's recurrent row, each head stored at its output
// position. Decode's gate (gdn_decode_gate) leaves the same bits. The norm
// weights are read in their stored type W: bfloat for an MLX target's, float
// for a GGUF's F32 norms.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth, class W>
inline void gdn_gate_token(device const bfloat *recurrent, device const bfloat *packed, device const W *norm_weight,
                           device bfloat *hidden, uint token, bool tiled, bool sigmoid_gate, uint lane,
                           uint simd_group) {
#pragma clang fp reassociate(off)
  constexpr uint Groups = HeadDim / 32;
  device const bfloat *row = recurrent + ulong(token) * ValueHeads * HeadDim;
  device const bfloat *gates = packed + ulong(token) * PackedWidth + ConvDim;
  device bfloat *out = hidden + ulong(token) * ValueHeads * HeadDim;
  W weight[Groups];
  for (uint g = 0; g < Groups; ++g) weight[g] = norm_weight[32 * g + lane];
  for (uint head = simd_group; head < ValueHeads; head += kRowSimdgroups) {
    float value[Groups], z[Groups];
    for (uint g = 0; g < Groups; ++g) {
      value[g] = float(row[head * HeadDim + 32 * g + lane]);
      z[g] = float(gates[head * HeadDim + 32 * g + lane]);
    }
    float total = 0.0f;
    for (uint g = 0; g < Groups; ++g) total += simd_sum(value[g] * value[g]);
    const float inverse = rsqrt(total / HeadDim + kRmsEpsilon);
    device bfloat *gated = out + gdn_output_head<KeyHeads, ValueHeads>(head, tiled) * HeadDim;
    for (uint g = 0; g < Groups; ++g) {
      const bfloat normalized = bfloat((value[g] * inverse) * float(weight[g]));
      // Qwen3.5 gates by silu(z), the Qwen4 architecture by sigmoid(z).
      gated[32 * g + lane] = bfloat((float(normalized) * (sigmoid_gate ? 1.0f : z[g])) /
                                    (1.0f + fast::exp2(-1.44269504089f * z[g])));
    }
  }
}

// W: the norm weights' stored type (float: a GGUF's F32 norms, _f32).
#define GDN_GATE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,  \
                               PackedWidth, W)                                \
  kernel void Name(                                                           \
      device const bfloat *recurrent [[buffer(0)]],                           \
      device const bfloat *packed [[buffer(1)]],                              \
      device const W *norm_weight [[buffer(2)]],                              \
      device bfloat *hidden [[buffer(3)]],                                    \
      constant GDNGatePrefillParams &params [[buffer(4)]],                    \
      uint token [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    gdn_gate_token<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(      \
        recurrent, packed, norm_weight, hidden, token,                        \
        (params.flags & GDN_TILED_HEADS) != 0,                                \
        (params.flags & GDN_SIGMOID_GATE) != 0, lane, simd_group);            \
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
