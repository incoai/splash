#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/state_codec.h"

// A decode threadgroup is one value head of one lane; its phases pass their operands in threadgroup memory.
// A step leaves its rows on a tape, and the lane's next step folds those it accepted into the state.
constant uint kDecodeSimdgroups = SPLASH_GDN_DECODE_SIMDGROUPS;

template <uint Rows, uint Simdgroups> constexpr uint gdn_decode_passes() {
  return (Rows + Simdgroups - 1) / Simdgroups;
}

// The rows of one value head that a lane folds into its state.
template <uint HeadDim, uint Rows> struct GdnPendingShared {
  bfloat keys[Rows * HeadDim];
  bfloat values[Rows * HeadDim];
  float decay[Rows];
  bfloat beta[Rows];
};

// The threadgroup operands of one value head; `values` is dimension-major, zeros past the block's last row.
template <uint HeadDim, uint Rows> struct GdnDecodeShared {
  static_assert(Rows % kDecodeSimdgroups == 0 && Rows <= SPLASH_TARGET_VERIFY_ROWS && Rows <= 32,
                "whole rows a simdgroup, and a lane of the simdgroup a row");
  bfloat queries[Rows * HeadDim];
  bfloat keys[Rows * HeadDim];
  bfloat values[HeadDim * Rows];
  bfloat rows[Rows * HeadDim];
  float decay[Rows];
  bfloat beta[Rows];
  uint paths[Rows];
  float coefficients[Rows * Rows];
  GdnPendingShared<HeadDim, Rows> pending;
};

// One layer's tape of one lane's step (metal/abi/GDN.h).
struct GdnTape {
  device bfloat *inputs;
  device bfloat *kv;
  device float *decay;
  device bfloat *beta;
};

template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim>
inline GdnTape gdn_tape(device uchar *tape, ulong offset) {
  constexpr uint KvWidth = (KeyHeads + ValueHeads) * HeadDim;
  device uchar *layer = tape + offset;
  return {reinterpret_cast<device bfloat *>(layer),
          reinterpret_cast<device bfloat *>(layer + gdn_tape_kv_offset(ConvDim)),
          reinterpret_cast<device float *>(layer + gdn_tape_decay_offset(ConvDim, KvWidth)),
          reinterpret_cast<device bfloat *>(
              layer + gdn_tape_beta_offset(ConvDim, KvWidth, ValueHeads))};
}

// One simdgroup per row, channels 32g + lane.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint Rows>
inline void gdn_load_pending(GdnTape tape, threadgroup GdnPendingShared<HeadDim, Rows> &pending, uint token,
                             uint row, uint value_head, uint lane) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  const uint k_column = value_head / (ValueHeads / KeyHeads) * HeadDim + lane;
  const uint v_column = KeyWidth + value_head * HeadDim + lane;
  for (uint g = 0; g < HeadDim / 32; ++g) {
    pending.keys[token * HeadDim + 32 * g + lane] = tape.kv[row * KvWidth + k_column + 32 * g];
    pending.values[token * HeadDim + 32 * g + lane] = tape.kv[row * KvWidth + v_column + 32 * g];
  }
  if (lane == 0) {
    pending.decay[token] = tape.decay[row * ValueHeads + value_head];
    pending.beta[token] = tape.beta[row * ValueHeads + value_head];
  }
}

// The path of a block row from the anchor (metal/abi/VerifyTree.h).
inline uint gdn_decode_path(device const SplashTreeRow *tree, uint row) {
  return tree[row].ancestors & ((2u << row) - 1u);
}

// The rows' conv+SiLU, q/k RMS norms and gates for one value head: one simdgroup per row, channels 32g + lane.
// A row's convolution reads its path's tokens, the block's from its packed rows, earlier ones from `history`.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows, uint Simdgroups>
inline void gdn_decode_prologue(
    device const bfloat *packed, device const bfloat *conv_weights,
    GdnConvHistory history, uint pending_path, device bfloat *conv_state_out,
    GdnTape pending_tape, GdnTape step_tape, device const SplashTreeRow *tree,
    uint rows, device const float *a_scale, device const bfloat *dt_bias,
    threadgroup GdnDecodeShared<HeadDim, Rows> &shared, uint value_head, uint lane,
    uint simd_group) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueWidth;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint AOffset = BOffset + ValueHeads;
  constexpr uint Groups = HeadDim / 32;
  static_assert(HeadDim == 128, "four channels per lane");
  const uint key_head = value_head / HeadsPerKey;
  // HeadsPerKey value heads share a key head's rows; the first of them writes the shared copies.
  const bool shared_writer = value_head % HeadsPerKey == 0;
  const bool carrier = simd_group < Taps - 1;
  const uint q_channel = key_head * HeadDim + lane;
  const uint k_channel = KeyWidth + q_channel;
  const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
  const uint k_column = key_head * HeadDim + lane;
  const uint v_column = KeyWidth + value_head * HeadDim + lane;

  // Loaded before the passes and stored after them: Apple9 miscompiles a carry stored within the first pass.
  bfloat carry_v[Groups], carry_q[Groups], carry_k[Groups];
  if (carrier) {
    for (uint g = 0; g < Groups; ++g) {
      carry_v[g] = history.at(simd_group, v_channel + 32 * g);
      carry_q[g] = shared_writer ? history.at(simd_group, q_channel + 32 * g) : bfloat(0.0f);
      carry_k[g] = shared_writer ? history.at(simd_group, k_channel + 32 * g) : bfloat(0.0f);
    }
  }
  constexpr uint Passes = gdn_decode_passes<Rows, Simdgroups>();
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint token = simd_group + pass * Simdgroups;
    if (token < uint(popcount(pending_path)))
      gdn_load_pending<KeyHeads, ValueHeads, HeadDim, Rows>(
          pending_tape, shared.pending, token, splash_path_row(pending_path, token), value_head, lane);

    // Past the block's rows, computes its last row again and writes none of it: skipping the work around the
    // reductions gives wrong tape rows and gates on Apple9.
    const uint computed = min(token, rows - 1);
    const bool writes = token < rows;
    // The block rows of the row's last Taps path tokens, its own last.
    const uint path = gdn_decode_path(tree, computed);
    uint path_rows[Taps];
    for (uint tap = Taps, up = path; tap-- > 0;) {
      path_rows[tap] = up ? 31 - clz(up) : 0;
      up &= ~(1u << path_rows[tap]);
    }
    const GdnConvTaps taps = gdn_conv_taps(packed, PackedWidth, history, popcount(path) - 1, path_rows);
    float q[Groups], k[Groups];
    bfloat v[Groups];
    for (uint g = 0; g < Groups; ++g) {
      q[g] = float(gdn_conv_silu(taps, conv_weights, q_channel + 32 * g));
      k[g] = float(gdn_conv_silu(taps, conv_weights, k_channel + 32 * g));
      v[g] = gdn_conv_silu(taps, conv_weights, v_channel + 32 * g);
    }
    GdnGates gates{};
    if (lane == 0)
      gates = gdn_gates(packed + computed * PackedWidth, dt_bias, a_scale,
                        BOffset, AOffset, value_head);
    float q_sum = 0.0f, k_sum = 0.0f;
    for (uint g = 0; g < Groups; ++g) {
      q_sum += simd_sum(q[g] * q[g]);
      k_sum += simd_sum(k[g] * k[g]);
    }
    const float q_scale = rsqrt(q_sum / HeadDim + kRmsEpsilon);
    const float k_scale = rsqrt(k_sum / HeadDim + kRmsEpsilon);
    device const bfloat *inputs = packed + computed * PackedWidth;
    for (uint g = 0; g < Groups; ++g) {
      const uint dim = 32 * g + lane;
      const bfloat query = bfloat(float(bfloat(q[g] * q_scale)) * 0.0078125f);
      const bfloat key = bfloat(float(bfloat(k[g] * k_scale)) * 0.08838834765f);
      // A row past the block's adds nothing to the products of its values.
      if (token < Rows)
        shared.values[dim * Rows + token] = writes ? v[g] : bfloat(0.0f);
      if (writes) {
        shared.queries[token * HeadDim + dim] = query;
        shared.keys[token * HeadDim + dim] = key;
        step_tape.inputs[token * ConvDim + v_channel + 32 * g] =
            inputs[v_channel + 32 * g];
        step_tape.kv[token * KvWidth + v_column + 32 * g] = v[g];
        if (shared_writer) {
          step_tape.inputs[token * ConvDim + q_channel + 32 * g] =
              inputs[q_channel + 32 * g];
          step_tape.inputs[token * ConvDim + k_channel + 32 * g] =
              inputs[k_channel + 32 * g];
          step_tape.kv[token * KvWidth + k_column + 32 * g] = key;
        }
      }
    }
    if (lane == 0 && writes) {
      const uint gate_index = token * ValueHeads + value_head;
      step_tape.beta[gate_index] = gates.beta;
      step_tape.decay[gate_index] = gates.decay;
      shared.beta[token] = gates.beta;
      shared.decay[token] = gates.decay;
      shared.paths[token] = path;
    }
  }
  if (carrier) {
    for (uint g = 0; g < Groups; ++g) {
      conv_state_out[simd_group * ConvDim + v_channel + 32 * g] = carry_v[g];
      if (shared_writer) {
        conv_state_out[simd_group * ConvDim + q_channel + 32 * g] = carry_q[g];
        conv_state_out[simd_group * ConvDim + k_channel + 32 * g] = carry_k[g];
      }
    }
  }
}

// Eight state rows of a value head in the layout of simdgroup_matrix products:
// a lane holds row fm, columns 8s + fn and the next of each step s of sixteen
// (sgmatrix::lane_map), so four lanes share a row and a row's sum over them is
// two shuffles, where rows spread over a whole simdgroup took a reduction each.
//
// A chain of up to this many rows advances the state for its outputs; a longer
// one, and every other tree, reads the committed state by products of eight
// rows, which cost as much for one.
#ifdef SPLASH_DIRECT_CHAIN_8
constant constexpr uint kGdnDirectRead = 8;
#else
constant constexpr uint kGdnDirectRead = 4;
#endif

// The first column a lane holds of a state row. A lane of four pairs holds every fourth step: with all sixteen,
// the fold alone lost values held in registers under shader validation.
template <uint Steps> __attribute__((always_inline)) inline uint gdn_first_column(sgmatrix::Lane at) {
  return Steps == 4 ? 8 * (at.fm % 4) + at.fn : at.fn;
}

// `row` points at the lane's first column.
template <uint Steps> inline float2 gdn_row_pair(threadgroup const bfloat *row, uint step) {
  constexpr uint Columns = 128 / Steps;
  return float2(float(row[Columns * step]), float(row[Columns * step + 1]));
}

// Sums a row in eight parts that meet in pairs, then over the four lanes that share it: fewer parts round worse.
template <uint Steps>
inline float gdn_row_product(thread const float2 (&state)[Steps], threadgroup const bfloat *row) {
#pragma clang fp reassociate(off)
  constexpr uint Parts = Steps / 4;
  float2 parts[Parts] = {};
  for (uint step = 0; step < Steps; step += Parts)
#pragma clang loop unroll(full)
    for (uint i = 0; i < Parts; ++i)
      parts[i] = fma(state[step + i], gdn_row_pair<Steps>(row, step + i), parts[i]);
  float2 pairs;
  if constexpr (Parts == 4) {
    pairs = (parts[0] + parts[1]) + (parts[2] + parts[3]);
  } else {
    static_assert(Parts == 1, "a lane holds the four parts, or one");
    pairs = parts[0] + simd_shuffle_xor(parts[0], 2);
    pairs += simd_shuffle_xor(pairs, 4);
  }
  float value = pairs.x + pairs.y;
  value += simd_shuffle_xor(value, 1);
  return value + simd_shuffle_xor(value, 8);
}

// S = d S + b (v - d S k) k'. The operations are fused and ordered as written, so that every kernel that folds or
// reads a state takes the same bits.
template <uint Steps>
inline void gdn_advance_row(thread float2 (&state)[Steps], threadgroup const bfloat *key, float value, float decay,
                            float beta) {
#pragma clang fp reassociate(off)
  const float delta = fma(-decay, gdn_row_product(state, key), value) * beta;
  for (uint step = 0; step < Steps; ++step)
    state[step] = fma(state[step], decay, gdn_row_pair<Steps>(key, step) * delta);
}

template <uint Steps, uint HeadDim, uint Rows>
inline void gdn_fold_rows(thread float2 (&state)[Steps], threadgroup const GdnPendingShared<HeadDim, Rows> &pending,
                          uint rows, uint value_dim, sgmatrix::Lane at) {
  for (uint token = 0; token < rows; ++token)
    gdn_advance_row(state, pending.keys + token * HeadDim + gdn_first_column<Steps>(at),
                    float(pending.values[token * HeadDim + value_dim]), pending.decay[token],
                    float(pending.beta[token]));
}

template <uint HeadDim, uint Rows>
inline void gdn_read_chain(thread float2 (&state)[HeadDim / 8], threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
                           uint rows, uint value_dim, sgmatrix::Lane at) {
#ifdef SPLASH_DIRECT_CHAIN_8
  // A sibling starts from the committed state, never the preceding sibling.
  // Replay only ancestors in increasing row order, as in single-row decode.
  bool chain = true;
  for (uint i=0;i<rows;++i) chain = chain && shared.paths[i] == (2u << i)-1u;
  if (!chain) {
    for (uint i=0;i<rows;++i) {
      float2 branch[HeadDim / 8];
      for (uint j=0;j<HeadDim/8;++j) branch[j]=state[j];
      for (uint bits=shared.paths[i];bits;bits&=bits-1) {
        uint t=ctz(bits);
        gdn_advance_row(branch,shared.keys+t*HeadDim+at.fn,float(shared.values[value_dim*Rows+t]),
                        shared.decay[t],float(shared.beta[t]));
      }
      float output=gdn_row_product(branch,shared.queries+i*HeadDim+at.fn);
      if (at.fn==0) shared.rows[i*HeadDim+value_dim]=bfloat(output);
    }
    return;
  }
#endif
  for (uint token = 0; token < rows; ++token) {
    gdn_advance_row(state, shared.keys + token * HeadDim + at.fn, float(shared.values[value_dim * Rows + token]),
                    shared.decay[token], float(shared.beta[token]));
    const float output = gdn_row_product(state, shared.queries + token * HeadDim + at.fn);
    if (at.fn == 0)
      shared.rows[token * HeadDim + value_dim] = bfloat(output);
  }
}

// Reads the committed state: each row's transformed query by the state, plus its path's values by their
// coefficients (gdn_decode_transform).
template <uint Blocks, uint HeadDim, uint Rows>
inline void gdn_read_block(thread const float2 (&state)[HeadDim / 8],
                           threadgroup GdnDecodeShared<HeadDim, Rows> &shared, uint rows, uint value_dim,
                           sgmatrix::Lane at) {
  constexpr uint Steps = HeadDim / 8;
  threadgroup const float *transformed = reinterpret_cast<threadgroup const float *>(shared.queries);
  float2 outputs[Blocks] = {};
  for (uint step = 0; step < Steps; ++step)
    for (uint n = 0; n < Blocks; ++n) {
      threadgroup const float *query = transformed + (8 * n + at.fn) * HeadDim + 8 * step + at.fm;
      sgmatrix::mma_acc<float>(outputs[n], state[step], float2(query[0], query[HeadDim]));
    }
  for (uint m = 0; m < Blocks; ++m) {
    threadgroup const bfloat *values = shared.values + value_dim * Rows + 8 * m + at.fn;
    const float2 value = float2(float(values[0]), float(values[1]));
    for (uint n = m; n < Blocks; ++n) {
      threadgroup const float *coefficient = shared.coefficients + (8 * n + at.fn) * Rows + 8 * m + at.fm;
      sgmatrix::mma_acc<float>(outputs[n], value, float2(coefficient[0], coefficient[Rows]));
    }
  }
  for (uint n = 0; n < Blocks; ++n)
    for (uint i = 0; i < 2; ++i) {
      const uint token = 8 * n + at.fn + i;
      if (token < rows)
        shared.rows[token * HeadDim + value_dim] = bfloat(outputs[n][i]);
    }
}

// Eight state rows a simdgroup at a time: the pending rows advance the state, which goes to state_out, then the
// block's rows read it. The next rows' state loads only then, to save registers.
template <uint HeadDim, uint Rows, class State, uint Simdgroups>
inline void gdn_decode_scan(device const State *state_in, device State *state_out,
                            threadgroup GdnDecodeShared<HeadDim, Rows> &shared, uint pending, uint rows, bool direct,
                            uint value_head, uint lane, uint simd_group) {
  constexpr uint Steps = HeadDim / 8, Batches = Steps / Simdgroups;
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const auto value_dim = [&](uint batch) { return 8 * (batch * Simdgroups + simd_group) + at.fm; };
  const auto first = [&](uint batch) {
    // The layer base already includes its 64-bit offset; the rest fits 32 bits.
    return (value_head * HeadDim + value_dim(batch)) * HeadDim + at.fn;
  };
  for (uint batch = 0; batch < Batches; ++batch) {
    float2 state[Steps];
    for (uint step = 0; step < Steps; ++step)
      state[step] = float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + first(batch) + 8 * step));
    gdn_fold_rows(state, shared.pending, pending, value_dim(batch), at);
    for (uint step = 0; step < Steps; ++step)
      *reinterpret_cast<device vec<State, 2> *>(state_out + first(batch) + 8 * step) = vec<State, 2>(state[step]);
    if (direct)
      gdn_read_chain(state, shared, rows, value_dim(batch), at);
    else if (rows > 8)
      gdn_read_block<Rows / 8>(state, shared, rows, value_dim(batch), at);
    else
      gdn_read_block<1>(state, shared, rows, value_dim(batch), at);
  }
}

// Every simdgroup reads the same paths, so every thread takes the same branch on it.
template <uint HeadDim, uint Rows>
inline bool gdn_decode_chain(threadgroup const GdnDecodeShared<HeadDim, Rows> &shared, uint rows, uint lane) {
  return simd_all(lane >= rows || shared.paths[lane] == (2u << lane) - 1u);
}

// Going up a row's path from z_D = q, with c_j = b_j (k_j . z_j) and z_j-1 = d_j (z_j - c_j k_j), its output is
// S z_-1 + sum_j c_j v_j, S being the state before the block's rows.
template <uint HeadDim, uint Rows, uint Simdgroups>
inline void gdn_decode_transform(threadgroup GdnDecodeShared<HeadDim, Rows> &shared, uint rows, uint lane,
                                 uint simd_group) {
#pragma clang fp reassociate(off)
  constexpr uint Passes = gdn_decode_passes<Rows, Simdgroups>();
  float z[Passes][4], coefficient[Passes];
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint token = simd_group + pass * Simdgroups;
    coefficient[pass] = 0.0f;
    if (token >= rows)
      continue;
    const uint path = shared.paths[token];
    threadgroup const bfloat *query = shared.queries + token * HeadDim + lane * 4;
    for (uint i = 0; i < 4; ++i)
      z[pass][i] = float(query[i]);
    for (uint up = path; up;) {
      const uint row = 31 - clz(up);
      up &= ~(1u << row);
      threadgroup const bfloat *key = shared.keys + row * HeadDim + lane * 4;
      float product = 0.0f;
      for (uint i = 0; i < 4; ++i)
        product = fma(float(key[i]), z[pass][i], product);
      const float c = float(shared.beta[row]) * simd_sum(product);
      const float d = shared.decay[row];
      for (uint i = 0; i < 4; ++i)
        z[pass][i] = d * fma(-c, float(key[i]), z[pass][i]);
      if (lane == row)
        coefficient[pass] = c;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *transformed = reinterpret_cast<threadgroup float *>(shared.queries);
  static_assert(sizeof(shared.queries) + sizeof(shared.keys) == Rows * HeadDim * sizeof(float),
                "the transformed queries take the q/k rows' place");
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint token = simd_group + pass * Simdgroups;
    if (token >= rows)
      continue;
    for (uint i = 0; i < 4; ++i)
      transformed[token * HeadDim + lane * 4 + i] = z[pass][i];
    if (lane < Rows)
      shared.coefficients[token * Rows + lane] = coefficient[pass];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows, class W>
inline void gdn_decode_gate(threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
                            device const bfloat *packed,
                            device const W *norm_weight, device bfloat *hidden,
                            bool tiled, bool sigmoid_gate, uint value_head, uint lane,
                            uint token) {
  threadgroup bfloat *row = shared.rows + token * HeadDim + lane;
  device const bfloat *gate = packed + token * PackedWidth + ConvDim + value_head * HeadDim + lane;
  device bfloat *output =
      hidden + (ulong(token) * ValueHeads + gdn_output_head<KeyHeads, ValueHeads>(value_head, tiled)) * HeadDim + lane;
  float4 value, weight, z;
  for (uint g = 0; g < HeadDim / 32; ++g) {
    value[g] = float(row[32 * g]);
    weight[g] = float(norm_weight[32 * g + lane]);
    z[g] = float(gate[32 * g]);
  }
  const bfloat4 gated = gdn_gated_norm(value, value, weight, z, sigmoid_gate);
  for (uint g = 0; g < HeadDim / 32; ++g) {
    output[32 * g] = gated[g];
    row[32 * g] = gated[g];
  }
}

// Grid {value heads, lanes}. `lanes` holds four buffers a lane: the state read, the state written, the pending
// rows' tape and the step's own tape.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows, class Table, class W, class State, uint Simdgroups>
inline void gdn_decode_batch_phase(
    device const bfloat *packed, device const bfloat *conv_weights, constant ulong *lanes,
    device const float *a_scale,
    device const bfloat *dt_bias,
    device const W *gdn_norm_weight, device bfloat *gdn_hidden,
    device const SplashTreeRow *tree,
    device const SplashLaneRows *lane_rows, constant GDNDecodeBatchParams &params,
    uint2 group, uint lane, uint simd_group,
    threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
    device bfloat *table, device float *sums) {
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint KvWidth = (KeyHeads + ValueHeads) * HeadDim;
  uint batch = group.y;
  device const uchar *current = splash_lane_buffer<const uchar>(lanes, batch, 4, 0);
  device uchar *next = splash_lane_buffer<uchar>(lanes, batch, 4, 1);
  const uint first_row = lane_rows[batch].first;
  const uint rows = lane_rows[batch].rows;
  packed += ulong(first_row) * PackedWidth;
  tree += first_row;
  device const bfloat *conv_state_in =
      reinterpret_cast<device const bfloat *>(
          current + ulong(params.layer) * params.conv_layer_bytes);
  device bfloat *conv_state_out = reinterpret_cast<device bfloat *>(
      next + ulong(params.layer) * params.conv_layer_bytes);
  device const State *state_in = reinterpret_cast<device const State *>(
      current + params.convolution_state_bytes +
      ulong(params.layer) * params.recurrent_layer_bytes);
  device State *state_out = reinterpret_cast<device State *>(
      next + params.convolution_state_bytes +
      ulong(params.layer) * params.recurrent_layer_bytes);

  const uint pending_path = params.pending_path[batch];
  const uint pending = popcount(pending_path);
  const ulong tape_layer = ulong(params.layer) * gdn_tape_layer_bytes(ConvDim, KvWidth, ValueHeads);
  const GdnTape pending_tape = gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(
      splash_lane_buffer<uchar>(lanes, batch, 4, 2), tape_layer);
  const GdnTape step_tape = gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(
      splash_lane_buffer<uchar>(lanes, batch, 4, 3), tape_layer);
  const GdnConvHistory history =
      gdn_conv_history(conv_state_in, pending_tape.inputs, ConvDim, ConvDim, pending, pending_path);

  device bfloat *lane_hidden = gdn_hidden + ulong(first_row) * ValueWidth;
  gdn_decode_prologue<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Simdgroups>(
      packed, conv_weights, history, pending_path, conv_state_out, pending_tape, step_tape, tree,
      rows, a_scale, dt_bias, shared, group.x, lane, simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef SPLASH_DIRECT_CHAIN_8
  const bool direct = rows <= kGdnDirectRead;
#else
  const bool direct = rows <= kGdnDirectRead && gdn_decode_chain(shared, rows, lane);
#endif
  if (!direct)
    gdn_decode_transform<HeadDim, Rows, Simdgroups>(shared, rows, lane, simd_group);
  gdn_decode_scan<HeadDim, Rows, State, Simdgroups>(state_in, state_out, shared, pending, rows, direct, group.x, lane,
                                                    simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // No barrier past here: a simdgroup's rows past the block's are done.
  const bool tiled = (params.flags & GDN_TILED_HEADS) != 0;
  constexpr uint Passes = gdn_decode_passes<Rows, Simdgroups>();
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint token = simd_group + pass * Simdgroups;
    if (token >= rows)
      return;
    gdn_decode_gate<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows>(
        shared, packed, gdn_norm_weight, lane_hidden, tiled,
        (params.flags & GDN_SIGMOID_GATE) != 0, group.x, lane, token);
    if (table) {
      // Blocks may share a table tile, each writing its own rows of it.
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint head = gdn_output_head<KeyHeads, ValueHeads>(group.x, tiled);
      const uint row = first_row + token;
      const uint tile = row / gguf_sg::kRows;
      for (uint g = 0; g < HeadDim / 64; ++g) {
        const uint column = head * HeadDim + g * 64 + 2 * lane;
        const uint local = token * HeadDim + g * 64 + 2 * lane;
        Table::write(table + ulong(tile) * ValueWidth * gguf_sg::kRows,
                     sums + ulong(tile) * Table::sums_per_tile(ValueWidth), ValueWidth,
                     column / 64, row % gguf_sg::kRows, lane, shared.rows[local], shared.rows[local + 1]);
      }
    }
  }
}

// W: the norm weights' stored type.
#define GDN_DECODE_BUFFERS(W) \
    device const bfloat *packed [[buffer(0)]], \
    device const bfloat *conv_weights [[buffer(1)]], device const float *a_scale [[buffer(2)]], \
    device const bfloat *dt_bias [[buffer(3)]], device const W *gdn_norm_weight [[buffer(4)]], \
    device bfloat *gdn_hidden [[buffer(5)]], device const SplashTreeRow *tree [[buffer(6)]], \
    device const SplashLaneRows *lane_rows [[buffer(7)]]
#define GDN_DECODE_THREADS \
    uint2 group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]
#define GDN_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, table, sums, Layout, W, State, \
                        Simdgroups) \
    threadgroup GdnDecodeShared<HeadDim, Rows> shared; \
    gdn_decode_batch_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Layout, W, State, \
                           Simdgroups>( \
        packed, conv_weights, lanes, a_scale, dt_bias, gdn_norm_weight, gdn_hidden, tree, lane_rows, params, \
        group, lane, simd_group, shared, table, sums);
// Entries without a table pass null pointers, which skip the write; their Layout only completes the template.
#define GDN_DECODE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, W, State, Simdgroups) \
  kernel void Name(GDN_DECODE_BUFFERS(W), \
      constant GDNDecodeBatchParams &params [[buffer(8)]], constant ulong *lanes [[buffer(9)]], \
      GDN_DECODE_THREADS) { \
    GDN_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, nullptr, nullptr, gguf_sg::Table16, W, \
                    State, Simdgroups) \
  }
#define GDN_DECODE_TABLE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Layout, W, State, \
                                Simdgroups) \
  kernel void Name(GDN_DECODE_BUFFERS(W), \
      device bfloat *table [[buffer(8)]], device float *sums [[buffer(9)]], \
      constant GDNDecodeBatchParams &params [[buffer(10)]], constant ulong *lanes [[buffer(11)]], \
      GDN_DECODE_THREADS) { \
    GDN_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, table, sums, Layout, W, State, \
                    Simdgroups) \
  }
// Each entry over an fp32 or a bf16 state (_bf16_state), of the narrow rows or a verify block's (_r16).
#define GDN_DECODE_STATES(Kernel, Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Simdgroups, ...) \
  Kernel(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, __VA_ARGS__, float, \
         Simdgroups) \
  Kernel(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, \
         __VA_ARGS__, bfloat, Simdgroups) \
  Kernel(Name##_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_TARGET_VERIFY_ROWS, __VA_ARGS__, \
         float, Simdgroups) \
  Kernel(Name##_bf16_state_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_TARGET_VERIFY_ROWS, \
         __VA_ARGS__, bfloat, Simdgroups)
// Every compiled shape (ops/GDN.cpp kCompiledGdn), with bf16 or F32 norms (_f32); a TableEntry also writes the
// out-projection's table.
#define GDN_DECODE_SHAPES(Entry, TableEntry) \
  Entry(verify_gdn_fused, 16, 48, 128, 10240, 16640, bfloat) \
  Entry(verify_gdn_fused_vh32, 16, 32, 128, 8192, 12544, bfloat) \
  TableEntry(verify_gdn_fused_table16, 16, 48, 128, 10240, 16640, gguf_sg::Table16, bfloat) \
  TableEntry(verify_gdn_fused_table16_vh32, 16, 32, 128, 8192, 12544, gguf_sg::Table16, bfloat) \
  Entry(verify_gdn_fused_f32, 16, 48, 128, 10240, 16640, float) \
  Entry(verify_gdn_fused_vh32_f32, 16, 32, 128, 8192, 12544, float) \
  TableEntry(verify_gdn_fused_table16_f32, 16, 48, 128, 10240, 16640, gguf_sg::Table16, float) \
  TableEntry(verify_gdn_fused_table16_vh32_f32, 16, 32, 128, 8192, 12544, gguf_sg::Table16, float) \
  Entry(verify_gdn_fused_vh64, 16, 64, 128, 12288, 20736, bfloat) \
  Entry(verify_gdn_fused_vh64_f32, 16, 64, 128, 12288, 20736, float) \
  TableEntry(verify_gdn_fused_table16_vh64, 16, 64, 128, 12288, 20736, gguf_sg::Table16, bfloat) \
  TableEntry(verify_gdn_fused_table16_vh64_f32, 16, 64, 128, 12288, 20736, gguf_sg::Table16, float) \
  Entry(verify_gdn_fused_p16512_f32, 16, 48, 128, 10240, 16512, float) \
  TableEntry(verify_gdn_fused_table16_p16512_f32, 16, 48, 128, 10240, 16512, gguf_sg::Table16, float)
