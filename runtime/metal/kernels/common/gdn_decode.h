#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/state_codec.h"

// Decode threadgroups are 256 threads, or 512 in the _sg16 kernels
// (GDN::decodeSimdgroups): one simdgroup per row of the lane's block (its
// SplashLaneRows: its first row and up to Rows rows), two rows each in a
// 16-row kernel of eight simdgroups, in the prologue and the gate, and in the
// recurrence sixteen of the head's 128 state rows, or eight, eight at a time. A
// kernel holds up to Rows rows of each lane's block and of its pending path:
// eight, or sixteen, which over chains of up to eight rows take up to 5% longer
// for their threadgroup memory (4.9% on a 16-core M5 Pro, 4.5% on a 32-core M5
// Max, 4.3% on a 10-core M4, 2.2% on a 12-core M6).
//
// A threadgroup is one value head of one lane, so a layer is only 48 of them
// per lane and each one's chain of memory round trips sets the layer's time
// (below the state traffic's bandwidth bound at one lane on both families).
// The phases therefore hand each other their operands in threadgroup memory
// instead of device memory, and the gate runs one simdgroup per row without
// barriers: over the 27B's 48 layers with DRAM-cold states that took 11-28%
// less time than the same phases through device memory, with the same bits.
// Sixteen simdgroups halve each one's state rows, so a threadgroup with a core
// of its own finishes its chain sooner (ops::KernelCalibration::gdn); each state
// row's arithmetic is the same, so are the bits.
//
// The block's rows are a tree (metal/abi/VerifyTree.h): a row's token follows
// the tokens of its path from the anchor, which its convolution reads and
// which its recurrent output advances the state through. The rows of a short
// chain (kGdnDirectRead) advance the state in turn; a longer one's and a
// tree's each read the state before the block along their own path
// (gdn_decode_transform), without a state per row and in one pass over the
// state where a row advancing it makes four.
//
// Which of a step's rows a lane accepts is known only after the step, so the
// state a step writes is the one before its rows: it leaves every row on the
// tape of the cell it writes, and the lane's next step, which reads that
// cell, folds the accepted path's rows into the state before its own rows. A
// step reads and writes the state once. A fold alone (gdn_fold_phase) folds
// the first rows of a step's accepted path as that next step would, for the
// state of a page the path reaches.
constant uint kDecodeSimdgroups = SPLASH_GDN_DECODE_SIMDGROUPS;

// The passes in which a threadgroup's Simdgroups simdgroups take the rows of
// a block, a row a simdgroup in turn.
template <uint Rows, uint Simdgroups> constexpr uint gdn_decode_passes() {
  return (Rows + Simdgroups - 1) / Simdgroups;
}

// The k, v and gates of one value head's rows a lane folds into its state,
// up to Rows of them: a step's pending rows, or the rows a fold alone folds.
template <uint HeadDim, uint Rows> struct GdnPendingShared {
  bfloat keys[Rows * HeadDim];
  bfloat values[Rows * HeadDim];
  float decay[Rows];
  bfloat beta[Rows];
};

// The threadgroup operands of one value head: the rows' prepared q/k, the
// head's v, the gates, the recurrent output rows and the rows' paths; the
// coefficients of the rows that read the state along their paths
// (gdn_decode_transform), whose transformed queries then take the q/k rows'
// place; and the pending rows, which the head folds into its state first. The
// v rows are held dimension-major, each dimension's rows in turn
// (values[dim * Rows + row]), as the products read them, those past the
// block's last zeros.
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

// One layer's tape of one lane's step (metal/abi/GDN.h): the rows'
// convolution inputs, their k rows (each key head's) then v rows, decay and
// beta.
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

// Tape row `row`, one value head's k, v and gates of it, to row `token` of
// threadgroup memory: one simdgroup per row, channels 32g + lane.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint Rows>
inline void gdn_load_pending(GdnTape tape, threadgroup GdnPendingShared<HeadDim, Rows> &pending, uint token,
                             uint row, uint value_head, uint lane) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  // The head's k and v columns of a tape row.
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

// The path of a block row from the anchor (metal/abi/VerifyTree.h): its
// ancestors, of the rows before it.
inline uint gdn_decode_path(device const SplashTreeRow *tree, uint row) {
  return tree[row].ancestors & ((2u << row) - 1u);
}

// The `rows` rows' conv+SiLU, q/k RMS norms and gates for one value head.
// One simdgroup per row holds channels 32g + lane (g = 0..3). RMS reduction
// sums each 32-channel group, then adds the four partials in channel order.
// A row's convolution reads the inputs of its path's tokens before it: those
// in the block from its packed rows, those before it from `history`: the
// carried rows of the state the lane's pending path leaves, which also go to
// conv_state_out. q/k/v and the gates go to threadgroup memory for the
// recurrence, beside the pending rows' k, v and gates from their tape; the
// rows' convolution inputs, k, v and gates go to this step's tape, from which
// the lane's next step folds in the path it accepts, and the rows' paths to
// threadgroup memory for the recurrence. A simdgroup's rows past the block's
// write none of theirs, but the pending rows and the state's carried rows.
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
  // The key head's q/k rows and conv carry are shared by HeadsPerKey value
  // heads; the first of them writes the shared copies.
  const bool shared_writer = value_head % HeadsPerKey == 0;
  const bool carrier = simd_group < Taps - 1;
  const uint q_channel = key_head * HeadDim + lane;
  const uint k_channel = KeyWidth + q_channel;
  const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
  // The head's k and v columns of a tape row.
  const uint k_column = key_head * HeadDim + lane;
  const uint v_column = KeyWidth + value_head * HeadDim + lane;

  // The carried rows are loaded before the rows' passes and go to
  // conv_state_out after them: Apple9 miscompiles a carry loaded and stored
  // within the first pass (gdn-decode's "convolution carry mismatch" on the
  // 16-row kernels, an M4 under macOS 26.6), and stored before the passes too
  // the 35B's 8-row chains took 3.3% longer at one lane and the 27B's 1.0% at
  // four (an M5 Pro).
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
    // Pending row `token` is the pending path's row at that depth.
    if (token < uint(popcount(pending_path)))
      gdn_load_pending<KeyHeads, ValueHeads, HeadDim, Rows>(
          pending_tape, shared.pending, token, splash_path_row(pending_path, token), value_head, lane);

    // A simdgroup past the block's rows computes the block's last row again
    // and writes none of it: it reads no packed row of the next block's, or
    // past the last block's end. Every simdgroup computes a row because the
    // prologue that skipped those rows' work around its reductions computed
    // wrong tape rows and gates on Apple9 (an M4 under macOS 26.6, at eight
    // rows a block, which skip nothing), though not on Apple10.
    const uint computed = min(token, rows - 1);
    const bool writes = token < rows;
    // The block rows of the row's last Taps path tokens, its own last, and
    // its depth, at which its convolution taps the history.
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
constant constexpr uint kGdnDirectRead = 4;

// The first column of the Steps pairs that a lane holds of a state row: one of
// each step above, or four in the fold alone of a path for a cached state
// (gdn_fold_phase). There a simdgroup holds two rows, sixteen lanes a row and a
// lane every fourth step from step fm % 4 on: with all sixteen in a lane that
// fold lost values held in registers under shader validation on an M6 (macOS
// 27). The sums meet in the same order, so both take the same bits.
template <uint Steps> __attribute__((always_inline)) inline uint gdn_first_column(sgmatrix::Lane at) {
  return Steps == 4 ? 8 * (at.fm % 4) + at.fn : at.fn;
}

// Pair `step` of a key or query row of those a lane holds, from the lane's
// first column on.
template <uint Steps> inline float2 gdn_row_pair(threadgroup const bfloat *row, uint step) {
  constexpr uint Columns = 128 / Steps;
  return float2(float(row[Columns * step]), float(row[Columns * step + 1]));
}

// A state row times a key or a query: a lane sums its 32 columns in eight
// parts, which meet in pairs, then the four lanes that share the row; a lane of
// four pairs holds two of those parts. In two parts a lane of sixteen, 6 to 16%
// more of a short chain's outputs than by a reduction across a whole simdgroup
// were not the recurrence's rounded to bf16.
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

// Advances a state row S through one token, S = d S + b (v - d S k) k'. The
// state rounds once and the update before it: rounding d S instead left 1.4 to
// 2.9 times the error in states of the 27B's and the 35B's layers after 2,048
// tokens. The operations are fused and ordered as written, here and in the
// functions beside it: a lane's rows take the same bits from every kernel that
// folds or reads them.
template <uint Steps>
inline void gdn_advance_row(thread float2 (&state)[Steps], threadgroup const bfloat *key, float value, float decay,
                            float beta) {
#pragma clang fp reassociate(off)
  const float delta = fma(-decay, gdn_row_product(state, key), value) * beta;
  for (uint step = 0; step < Steps; ++step)
    state[step] = fma(state[step], decay, gdn_row_pair<Steps>(key, step) * delta);
}

// Folds the first `rows` rows of `pending` into the Steps pairs that a lane
// holds of state row `value_dim`: the same arithmetic wherever a lane's rows are
// folded, a step's pending ones or a fold's alone.
template <uint Steps, uint HeadDim, uint Rows>
inline void gdn_fold_rows(thread float2 (&state)[Steps], threadgroup const GdnPendingShared<HeadDim, Rows> &pending,
                          uint rows, uint value_dim, sgmatrix::Lane at) {
  for (uint token = 0; token < rows; ++token)
    gdn_advance_row(state, pending.keys + token * HeadDim + gdn_first_column<Steps>(at),
                    float(pending.values[token * HeadDim + value_dim]), pending.decay[token],
                    float(pending.beta[token]));
}

// The outputs of a chain of up to kGdnDirectRead rows at a lane's state row,
// which each row advances.
template <uint HeadDim, uint Rows>
inline void gdn_read_chain(thread float2 (&state)[HeadDim / 8], threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
                           uint rows, uint value_dim, sgmatrix::Lane at) {
  for (uint token = 0; token < rows; ++token) {
    gdn_advance_row(state, shared.keys + token * HeadDim + at.fn, float(shared.values[value_dim * Rows + token]),
                    shared.decay[token], float(shared.beta[token]));
    const float output = gdn_row_product(state, shared.queries + token * HeadDim + at.fn);
    if (at.fn == 0)
      shared.rows[token * HeadDim + value_dim] = bfloat(output);
  }
}

// The outputs of Blocks blocks of eight of the block's rows at eight state
// rows, from the committed state: each row's transformed query by the state,
// and its path's values by their coefficients (gdn_decode_transform), whose
// blocks above the diagonal are zeros. A zero times a value that is not finite
// is a NaN, so such a row spoils every row of its lane from its own eight on,
// where a chain's rows in turn spoil the ones after it.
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

// Delta-rule recurrence over 128 state rows, eight a simdgroup at a time. The
// pending rows advance the incoming state to the committed one, which goes to
// state_out; each of the block's `rows` rows reads that one along its path, or
// a short chain's rows (`direct`) advance it in turn, and their outputs go to
// threadgroup memory for the gate. The next rows' state is loaded once these
// rows are done: held beside them it took registers that let fewer
// threadgroups share a core, 4-30% longer on a 10-core M4. State is the stored
// element: float, or bfloat, widened as it is loaded and rounded to nearest
// even as it is stored; the arithmetic is fp32 with either.
template <uint HeadDim, uint Rows, class State, uint Simdgroups>
inline void gdn_decode_scan(device const State *state_in, device State *state_out,
                            threadgroup GdnDecodeShared<HeadDim, Rows> &shared, uint pending, uint rows, bool direct,
                            uint value_head, uint lane, uint simd_group) {
  constexpr uint Steps = HeadDim / 8, Batches = Steps / Simdgroups;
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const auto value_dim = [&](uint batch) { return 8 * (batch * Simdgroups + simd_group) + at.fm; };
  const auto first = [&](uint batch) {
    // The layer base already includes its 64-bit offset. The compiled
    // shapes have at most 64 heads of 128 x 128 elements within a layer.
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

// Whether the block's `rows` rows are a chain, each row's parent the row
// before it, from their paths the prologue left. Every simdgroup reads the
// same paths, so every thread takes the same branch on it.
template <uint HeadDim, uint Rows>
inline bool gdn_decode_chain(threadgroup const GdnDecodeShared<HeadDim, Rows> &shared, uint rows, uint lane) {
  return simd_all(lane >= rows || shared.paths[lane] == (2u << lane) - 1u);
}

// A row's output from the state before the block's rows: with S_j the
// state after the j-th token of its path (S_-1 the committed state), each
// token's update S_j = d_j S_j-1 (I - b_j k_j k_j^T) + b_j v_j k_j^T gives
// S_j z = S_j-1 (d_j (z - c k_j)) + c v_j for c = b_j (k_j . z), so the
// row's output S_D q = S_-1 z_-1 + sum_j c_j v_j, where z_D = q and z_j-1 =
// d_j (z_j - c_j k_j), going up the path from the row to the anchor. One
// simdgroup per row transforms its query: its path, the coefficient of each
// of its rows (zero for the others) and its transformed query z_-1, which
// takes the q/k rows' place once every row read them, go to threadgroup
// memory for gdn_decode_scan. Of a value that its path's later rows write over
// under the same key, an output keeps some 2^-24, as the coefficients round
// (a prompt's scan in blocks does so too, common/gdn_blocks.h); the state,
// which the fold advances row by row, does not.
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

// Gated RMSNorm of one row's recurrent output for this value head, one
// simdgroup per row with dimensions 32g + lane: the lane assignment and the
// channel-order sum of the four simd_sum partials reproduce the prefill gate,
// gdn_gate_phase, whose four simdgroups add their partials in that order.
// Reassociation is off and the operations are written in the order the
// compiler emits for gdn_gate_phase, so the rows are bitwise the same: with
// fast-math reassociation this shape rounded about one output in 10^5
// differently. Leaves the gated row in shared.rows for the out-projection
// table.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows, class W>
inline void gdn_decode_gate(threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
                            device const bfloat *packed,
                            device const W *norm_weight, device bfloat *hidden,
                            bool tiled, bool sigmoid_gate, uint value_head, uint lane,
                            uint token) {
#pragma clang fp reassociate(off)
  constexpr uint Groups = HeadDim / 32;
  constexpr uint ZOffset = ConvDim;
  const ulong row = ulong(token) * ValueHeads;
  const ulong hidden_base =
      (row + gdn_output_head<KeyHeads, ValueHeads>(value_head, tiled)) *
      HeadDim;
  bfloat gate[Groups];
  W weight[Groups];
  float value[Groups];
  for (uint g = 0; g < Groups; ++g) {
    const uint dim = 32 * g + lane;
    gate[g] = packed[token * PackedWidth + ZOffset + value_head * HeadDim + dim];
    weight[g] = norm_weight[dim];
    value[g] = float(shared.rows[token * HeadDim + dim]);
  }
  float total = 0.0f;
  for (uint g = 0; g < Groups; ++g)
    total += simd_sum(value[g] * value[g]);
  const float inverse = rsqrt(total / HeadDim + kRmsEpsilon);
  for (uint g = 0; g < Groups; ++g) {
    const uint dim = 32 * g + lane;
    const bfloat normalized = bfloat((value[g] * inverse) * float(weight[g]));
    const float z = float(gate[g]);
    // Qwen3.5 gates by silu(z), the Qwen4 architecture by sigmoid(z).
    const bfloat gated = bfloat((float(normalized) * (sigmoid_gate ? 1.0f : z)) /
                                (1.0f + fast::exp2(-1.44269504089f * z)));
    hidden[hidden_base + dim] = gated;
    shared.rows[token * HeadDim + dim] = gated;
  }
}

// Grid {value heads, lanes}, Simdgroups simdgroups a threadgroup. `lanes`
// holds four sets a lane (ops::GDN::addDecode): the state of the cell before
// the step, which it reads, and of the cell after it, which it writes, then
// those cells' tapes, the pending rows it folds in and its own rows.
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
  // The lane's block of the step's rows.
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
  const bool direct = rows <= kGdnDirectRead && gdn_decode_chain(shared, rows, lane);
  if (!direct)
    gdn_decode_transform<HeadDim, Rows, Simdgroups>(shared, rows, lane, simd_group);
  gdn_decode_scan<HeadDim, Rows, State, Simdgroups>(state_in, state_out, shared, pending, rows, direct, group.x, lane,
                                                    simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The gate and the table need no barrier past here: a simdgroup's rows
  // past the block's are done.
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
      // Each group owns this head for the block's rows; each simdgroup
      // writes the table of the row it just gated, in the table tile that
      // holds the row (blocks may share a tile, each writing its own rows of
      // it).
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

// W: the norm weights' stored type (float: a GGUF's F32 norms, _f32).
// tree: the step's tree rows, a lane's block's from its first row;
// lane_rows: each lane's block.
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
// The out-projection's table (Layout: gguf_sg::Table16).
#define GDN_DECODE_TABLE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Layout, W, State, \
                                Simdgroups) \
  kernel void Name(GDN_DECODE_BUFFERS(W), \
      device bfloat *table [[buffer(8)]], device float *sums [[buffer(9)]], \
      constant GDNDecodeBatchParams &params [[buffer(10)]], constant ulong *lanes [[buffer(11)]], \
      GDN_DECODE_THREADS) { \
    GDN_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, table, sums, Layout, W, State, \
                    Simdgroups) \
  }
// Each entry over an fp32 state and, as Name_bf16_state, a bf16 one, of the
// narrow rows (SPLASH_GDN_NARROW_ROWS) and, as ..._r16, of a verify block's,
// each of eight simdgroups and, as ..._sg16, of sixteen.
#define GDN_DECODE_STATES(Kernel, Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Simdgroups, ...) \
  Kernel(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, __VA_ARGS__, float, \
         Simdgroups) \
  Kernel(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, \
         __VA_ARGS__, bfloat, Simdgroups) \
  Kernel(Name##_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_TARGET_VERIFY_ROWS, __VA_ARGS__, \
         float, Simdgroups) \
  Kernel(Name##_bf16_state_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_TARGET_VERIFY_ROWS, \
         __VA_ARGS__, bfloat, Simdgroups)
// Every compiled shape's decode kernels (ops/GDN.cpp kCompiledGdn), as
// Entry(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) and, as
// TableEntry(..., Layout, W), those that also write the out-projection's
// table: Table16 feeds the register tile, after norms that are F32 (a GGUF's,
// _f32) or bf16 (an MLX target's). The 48 value heads of 16640-column rows,
// the 32 of Qwen4-35B-A3B (_vh32), the 64 of Qwen3.5-122B-A10B (_vh64) and
// the 48 of Qwen3.8-Flash-Next's 16512-column rows (_p16512), whose norms
// load as F32 from its GGUFs and its MLX images (model/SafetensorsImage.hpp
// float32Norms).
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
