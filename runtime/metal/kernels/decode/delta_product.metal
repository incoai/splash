// A decode step's delta product, one head of a lane a threadgroup, and the fold of its accepted rows. A step leaves its
// rows on its tape, reads them there itself, and the lane's next step folds those it accepted into the state.
#include "metal/kernels/common/delta_product.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/state_codec.h"

constant constexpr uint kRows = SPLASH_TARGET_VERIFY_ROWS, kSimdgroups = SPLASH_GDN_DECODE_SIMDGROUPS;
constant constexpr uint kThreads = 32 * kSimdgroups;
static_assert(kSimdgroups * 8 == kValue, "the simdgroups hold a head's state rows, eight each");

// One layer's tape of one lane's step (metal/abi/DeltaProduct.h). An update's gate is at row x heads x updates.
struct DeltaTape {
  device bfloat *inputs, *kv;
  device float *decay, *beta;

  device bfloat *key(uint row, uint head, uint update) const {
    return kv + row * (kChannels - kHeads * kKey) + delta_key_channel(head, update) - kHeads * kKey;
  }
  device bfloat *value(uint row, uint head, uint update) const {
    return kv + row * (kChannels - kHeads * kKey) + delta_value_channel(head, update) - kHeads * kKey;
  }
  device float &decay_of(uint row, uint head) const { return decay[row * kHeads + head]; }
  device float &beta_of(uint row, uint head, uint update) const {
    return beta[(row * kHeads + head) * kUpdates + update];
  }
};
inline DeltaTape delta_tape(device uchar *tape, uint layer) {
  tape += layer * delta_product_tape_layer_bytes(kHeads);
  return {reinterpret_cast<device bfloat *>(tape),
          reinterpret_cast<device bfloat *>(tape + delta_product_tape_kv_offset(kHeads)),
          reinterpret_cast<device float *>(tape + delta_product_tape_decay_offset(kHeads)),
          reinterpret_cast<device float *>(tape + delta_product_tape_beta_offset(kHeads))};
}

// The convolution rows that `history` leaves, into a cell's.
inline void delta_carry(GdnConvHistory history, device bfloat *carried, uint head, uint thread_index) {
  delta_each_channel(head, thread_index, kThreads, [&](uint channel) {
    for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row)
      carried[row * kChannels + channel] = history.at(row, channel);
  });
}

// Eight state rows a simdgroup, as simdgroup_matrix products read them: a lane holds row fm, columns 8 s + fn and the
// next of each step s (sgmatrix::lane_map).
struct DeltaStateRows {
  float2 at[kKey / 8];

  // From and to the lane's first column of its row.
  template <class State> void load(device const State *columns) {
    for (uint step = 0; step < kKey / 8; ++step)
      at[step] = float2(*reinterpret_cast<device const vec<State, 2> *>(columns + 8 * step));
  }
  template <class State> void store(device State *columns) const {
    for (uint step = 0; step < kKey / 8; ++step)
      *reinterpret_cast<device vec<State, 2> *>(columns + 8 * step) = vec<State, 2>(at[step]);
  }
};

// Folds the first `count` rows of `path`: S = d S, then S += b (v - S k) k' for each update. A step and the fold both
// take them from here, for the same bits.
inline void delta_fold_rows(thread DeltaStateRows &state, DeltaTape tape, uint path, uint count, uint head,
                            uint value_dim, uint first_column) {
#pragma clang fp reassociate(off)
  constexpr uint Steps = kKey / 8;
  for (; count; --count, path &= path - 1) {
    const uint row = ctz(path);
    // Loaded together, as each update waits for the one before it.
    bfloat2 keys[kUpdates][Steps];
#pragma clang loop unroll(full)
    for (uint update = 0; update < kUpdates; ++update)
#pragma clang loop unroll(full)
      for (uint step = 0; step < Steps; ++step)
        keys[update][step] =
            *reinterpret_cast<device const bfloat2 *>(tape.key(row, head, update) + first_column + 8 * step);
#pragma clang loop unroll(full)
    for (uint update = 0; update < kUpdates; ++update) {
      float2 parts[4] = {};
      for (uint step = 0; step < Steps; ++step)
        parts[step % 4] = fma(state.at[step], float2(keys[update][step]), parts[step % 4]);
      const float2 sums = (parts[0] + parts[1]) + (parts[2] + parts[3]);
      float memory = sums.x + sums.y;
      memory += simd_shuffle_xor(memory, 1);
      memory += simd_shuffle_xor(memory, 8);
      const float decay = update ? 1.0f : tape.decay_of(row, head);
      const float delta =
          fma(-decay, memory, float(tape.value(row, head, update)[value_dim])) * tape.beta_of(row, head, update);
      for (uint step = 0; step < Steps; ++step)
        state.at[step] = fma(state.at[step], decay, float2(keys[update][step]) * delta);
    }
  }
}

// `coefficients` weigh the values of every update of the block's rows.
struct DeltaDecodeShared {
  float queries[kRows][kKey];
  float coefficients[kRows][kRows * kUpdates];
  bfloat outputs[kRows][kValue];
};

// The taps of the block row that ends `path`: the path's last rows, before them the history's.
inline GdnConvTaps delta_path_taps(device const bfloat *packed, GdnConvHistory history, uint path) {
  GdnConvTaps taps;
  const uint depth = popcount(path) - 1;
  for (uint tap = SPLASH_GDN_CONVOLUTION_TAPS; tap-- > 0;) {
    const uint row = path ? 31 - clz(path) : 0;
    taps.row_of[tap] = path ? packed + row * kPackedWidth : history.row_of[depth + tap];
    path &= ~(1u << row);
  }
  return taps;
}

// The path of a block row from the anchor (metal/abi/VerifyTree.h).
inline uint delta_path(device const SplashTreeRow *tree, uint row) {
  return tree[row].ancestors & ((2u << row) - 1u);
}

// A simdgroup takes the query of every other row, or the key and value of one of its updates.
inline void delta_decode_convolve(device const bfloat *packed, device const bfloat *conv_weights,
                                  GdnConvHistory history, DeltaTape tape, device const SplashTreeRow *tree, uint rows,
                                  device const float *rates, device const float *time_bias,
                                  threadgroup DeltaDecodeShared &shared, uint head, uint simd_group, uint lane) {
  constexpr uint Parts = 1 + kUpdates;
  static_assert(kSimdgroups == 2 * Parts, "the simdgroups take two rows at a time");
  const bool query = simd_group % Parts == 0;
  const uint update = query ? 0 : simd_group % Parts - 1;
  const uint channel = (query ? delta_query_channel(head) : delta_key_channel(head, update)) + 4 * lane;
  const uint value_channel = delta_value_channel(head, update) + 2 * lane;
  const DeltaFilters<4> filters(conv_weights, channel);
  const DeltaFilters<2> value_filters(conv_weights, value_channel);
  for (uint row = simd_group / Parts; row < rows; row += 2) {
    const GdnConvTaps taps = delta_path_taps(packed, history, delta_path(tree, row));
    float4 inputs[SPLASH_GDN_CONVOLUTION_TAPS];
    float2 value_inputs[SPLASH_GDN_CONVOLUTION_TAPS];
    for (uint tap = 0; tap < SPLASH_GDN_CONVOLUTION_TAPS; ++tap) {
      inputs[tap] = delta_channels<4>(taps.row_of[tap], channel);
      value_inputs[tap] = query ? 0.0f : delta_channels<2>(taps.row_of[tap], value_channel);
    }
    const bfloat4 normalized = delta_normalize(float4(filters(inputs)), query);
    device const bfloat *packed_row = packed + row * kPackedWidth;
    if (query) {
      reinterpret_cast<threadgroup float4 *>(shared.queries[row])[lane] = float4(normalized);
      if (lane == 0) tape.decay_of(row, head) = delta_decay(packed_row, time_bias, rates, head);
      continue;
    }
    reinterpret_cast<device bfloat4 *>(tape.key(row, head, update))[lane] = normalized;
    reinterpret_cast<device bfloat2 *>(tape.value(row, head, update))[lane] = value_filters(value_inputs);
    if (lane == 0) tape.beta_of(row, head, update) = delta_beta(packed_row, head, update);
  }
}

// Going up a row's path from z = q: for each update from the last on, c = b (k . z) and z -= c k, then once a row
// z *= d. The row's output is S z + sum c v, S being the state before the block's rows.
inline void delta_decode_climb(DeltaTape tape, device const SplashTreeRow *tree, uint rows,
                               threadgroup DeltaDecodeShared &shared, uint head, uint simd_group, uint lane) {
  for (uint row = simd_group; row < rows; row += kSimdgroups) {
    for (uint i = lane; i < kRows * kUpdates; i += 32) shared.coefficients[row][i] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4 &query = reinterpret_cast<threadgroup float4 *>(shared.queries[row])[lane];
    float4 z = query;
    for (uint path = delta_path(tree, row); path;) {
      const uint at = 31 - clz(path);
      path &= ~(1u << at);
      for (uint update = kUpdates; update-- > 0;) {
        const float4 key = float4(reinterpret_cast<device const bfloat4 *>(tape.key(at, head, update))[lane]);
        const float c = tape.beta_of(at, head, update) * simd_sum(dot(key, z));
        z = fma(-c, key, z);
        if (lane == 0) shared.coefficients[row][at * kUpdates + update] = c;
      }
      z *= tape.decay_of(at, head);
    }
    query = z;
  }
}

// Reads the state for up to 8 Tiles rows.
template <uint Tiles>
inline void delta_decode_read(thread const DeltaStateRows &state, DeltaTape tape, uint rows,
                              threadgroup DeltaDecodeShared &shared, uint head, uint value_dim, sgmatrix::Lane at) {
  const uint updates = rows * kUpdates;
  float2 outputs[Tiles] = {};
  for (uint step = 0; step < kKey / 8; ++step)
    for (uint n = 0; n < Tiles; ++n) {
      threadgroup const float *query = shared.queries[8 * n + at.fn] + 8 * step + at.fm;
      sgmatrix::mma_acc<float>(outputs[n], state.at[step], float2(query[0], query[kKey]));
    }
  // Zeros past the block's last update.
  const auto value = [&](uint update) {
    return update < updates ? float(tape.value(update / kUpdates, head, update % kUpdates)[value_dim]) : 0.0f;
  };
  for (uint first = 0; first < updates; first += 8) {
    const float2 values(value(first + at.fn), value(first + at.fn + 1));
    for (uint n = 0; n < Tiles; ++n) {
      threadgroup const float *coefficient = shared.coefficients[8 * n + at.fn] + first + at.fm;
      sgmatrix::mma_acc<float>(outputs[n], values, float2(coefficient[0], coefficient[kRows * kUpdates]));
    }
  }
  for (uint n = 0; n < Tiles; ++n)
    for (uint i = 0; i < 2; ++i)
      if (const uint row = 8 * n + at.fn + i; row < rows) shared.outputs[row][value_dim] = bfloat(outputs[n][i]);
}

// Grid {heads, lanes}. `lanes` holds four buffers a lane: the state read, the state written, then the tapes of the
// pending rows and of the step.
template <class State>
inline void delta_decode(device const bfloat *packed, device const bfloat *conv_weights, device const float *rates,
                         device const float *time_bias, device const float *norm, device bfloat *hidden,
                         device const SplashTreeRow *tree, device const SplashLaneRows *lane_rows,
                         device bfloat *table, device float *sums, constant GDNDecodeBatchParams &params,
                         constant ulong *lanes, threadgroup DeltaDecodeShared &shared, uint2 group, uint simd_group,
                         uint lane) {
  const uint head = group.x, batch = group.y, first_row = lane_rows[batch].first, rows = lane_rows[batch].rows;
  const uint pending_path = params.pending_path[batch], pending = popcount(pending_path), width = kHeads * kValue;
  device const uchar *current = splash_lane_buffer<const uchar>(lanes, batch, 4, 0);
  device uchar *next = splash_lane_buffer<uchar>(lanes, batch, 4, 1);
  const DeltaTape pending_tape = delta_tape(splash_lane_buffer<uchar>(lanes, batch, 4, 2), params.layer),
                  tape = delta_tape(splash_lane_buffer<uchar>(lanes, batch, 4, 3), params.layer);
  packed += ulong(first_row) * kPackedWidth;
  tree += first_row;
  const ulong conv_layer = ulong(params.layer) * params.conv_layer_bytes;
  const GdnConvHistory history = gdn_conv_history(reinterpret_cast<device const bfloat *>(current + conv_layer),
                                                  pending_tape.inputs, kChannels, kChannels, pending, pending_path);
  delta_decode_convolve(packed, conv_weights, history, tape, tree, rows, rates, time_bias, shared, head, simd_group,
                        lane);
  const uint thread_index = 32 * simd_group + lane;
  delta_carry(history, reinterpret_cast<device bfloat *>(next + conv_layer), head, thread_index);
  delta_each_channel(head, thread_index, kThreads, [&](uint channel) {
    for (uint row = 0; row < rows; ++row)
      tape.inputs[row * kChannels + channel] = packed[row * kPackedWidth + channel];
  });
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  delta_decode_climb(tape, tree, rows, shared, head, simd_group, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint value_dim = 8 * simd_group + at.fm;
  const ulong recurrent_layer = params.convolution_state_bytes + ulong(params.layer) * params.recurrent_layer_bytes;
  const uint cell = (head * kValue + value_dim) * kKey + at.fn;
  DeltaStateRows state;
  state.load(reinterpret_cast<device const State *>(current + recurrent_layer) + cell);
  delta_fold_rows(state, pending_tape, pending_path, pending, head, value_dim, at.fn);
  state.store(reinterpret_cast<device State *>(next + recurrent_layer) + cell);
  if (rows > 8) delta_decode_read<2>(state, tape, rows, shared, head, value_dim, at);
  else delta_decode_read<1>(state, tape, rows, shared, head, value_dim, at);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Two rows a simdgroup, sixteen lanes each, the second none past the block's last.
  if (simd_group >= rows) return;
  const uint second = simd_group + kSimdgroups, row = lane < 16 || second >= rows ? simd_group : second;
  const uint dim = 4 * (lane % 16), column = head * kValue + dim;
  threadgroup bfloat4 &output = *reinterpret_cast<threadgroup bfloat4 *>(shared.outputs[row] + dim);
  const bfloat4 gated = delta_gated_norm(
      float4(output),
      float4(*reinterpret_cast<device const bfloat4 *>(packed + row * kPackedWidth + kChannels + column)),
      float4(*reinterpret_cast<device const float4 *>(norm + column)));
  if (lane < 16 || second < rows) {
    *reinterpret_cast<device bfloat4 *>(hidden + ulong(first_row + row) * width + column) = gated;
    output = gated;
  }
  if (!table) return;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // Blocks may share a table tile, each writing its own rows of it.
  for (uint local = simd_group; local < rows; local += kSimdgroups) {
    const uint tile = (first_row + local) / gguf_sg::kRows;
    gguf_sg::Table16::write(table + ulong(tile) * width * gguf_sg::kRows,
                            sums + ulong(tile) * gguf_sg::Table16::sums_per_tile(width), width, head,
                            (first_row + local) % gguf_sg::kRows, lane, shared.outputs[local][2 * lane],
                            shared.outputs[local][2 * lane + 1]);
  }
}

#define DELTA_DECODE_BUFFERS                                                                                          \
  device const bfloat *packed [[buffer(0)]], device const bfloat *conv_weights [[buffer(1)]],                       \
      device const float *rates [[buffer(2)]], device const float *time_bias [[buffer(3)]],                          \
      device const float *norm [[buffer(4)]], device bfloat *hidden [[buffer(5)]],                                   \
      device const SplashTreeRow *tree [[buffer(6)]], device const SplashLaneRows *lane_rows [[buffer(7)]]
#define DELTA_DECODE_THREADS                                                                                         \
  uint2 group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]]
#define DELTA_DECODE_BODY(State, table, sums)                                                                        \
  threadgroup DeltaDecodeShared shared;                                                                              \
  delta_decode<State>(packed, conv_weights, rates, time_bias, norm, hidden, tree, lane_rows, table, sums, params,    \
                      lanes, shared, group, simd_group, lane);
// Over an fp32 state and, as ..._bf16_state, a bf16 one; _table16 also writes the out-projection's table.
#define DELTA_DECODE_ENTRY(Suffix, State)                                                                            \
  kernel void delta_product_decode##Suffix(DELTA_DECODE_BUFFERS, constant GDNDecodeBatchParams &params [[buffer(8)]], \
                                           constant ulong *lanes [[buffer(9)]], DELTA_DECODE_THREADS) {              \
    DELTA_DECODE_BODY(State, nullptr, nullptr)                                                                       \
  }                                                                                                                  \
  kernel void delta_product_decode_table16##Suffix(                                                                  \
      DELTA_DECODE_BUFFERS, device bfloat *table [[buffer(8)]], device float *sums [[buffer(9)]],                    \
      constant GDNDecodeBatchParams &params [[buffer(10)]], constant ulong *lanes [[buffer(11)]],                    \
      DELTA_DECODE_THREADS) {                                                                                        \
    DELTA_DECODE_BODY(State, table, sums)                                                                            \
  }
DELTA_DECODE_ENTRY(, float)
DELTA_DECODE_ENTRY(_bf16_state, bfloat)

// Folds the first `rows` rows of a lane's accepted path into the state before them, written to `fold` as int8 codes or,
// Exact, as it runs. Nothing when the path holds fewer. Grid {heads, layers}.
template <class State, bool Exact>
inline void delta_fold(device const uchar *state_in, device uchar *fold, device uchar *tapes, uint path,
                       constant GDNFoldParams &params, uint2 group, uint simd_group, uint lane) {
  if (uint(popcount(path)) < params.rows) return;
  const uint head = group.x, layer = group.y;
  const DeltaTape tape = delta_tape(tapes, layer);
  const ulong conv_layer = layer * params.conv_layer_bytes;
  delta_carry(gdn_conv_history(reinterpret_cast<device const bfloat *>(state_in + conv_layer), tape.inputs, kChannels,
                               kChannels, params.rows, path),
              reinterpret_cast<device bfloat *>(fold + conv_layer), head, 32 * simd_group + lane);
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint value_dim = 8 * simd_group + at.fm, cell = (head * kValue + value_dim) * kKey + at.fn;
  device const State *recurrent = reinterpret_cast<device const State *>(
      state_in + params.convolution_state_bytes + layer * params.recurrent_layer_bytes);
  device char *codes = reinterpret_cast<device char *>(fold + params.convolution_state_bytes +
                                                       layer * params.codes_layer_bytes);
  DeltaStateRows state;
  state.load(recurrent + cell);
  delta_fold_rows(state, tape, path, params.rows, head, value_dim, at.fn);
  if (Exact) {
    state.store(reinterpret_cast<device State *>(codes) + cell);
    return;
  }
  // A codec block is four steps of a row's four lanes.
  constexpr uint Steps = SPLASH_STATE_CODEC_BLOCK / 8;
  device bfloat *scales = reinterpret_cast<device bfloat *>(codes + state_codec_scales_offset(kHeads * kValue, kKey));
  for (uint first = 0; first < kKey / 8; first += Steps) {
    float2 stored[Steps];
    uint amax = 0;
    for (uint i = 0; i < Steps; ++i) {
      stored[i] = float2(vec<State, 2>(state.at[first + i]));
      amax = max(amax, max(state_codec_magnitude(stored[i].x), state_codec_magnitude(stored[i].y)));
    }
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 8));
    const bfloat scale = state_codec_scale(amax);
    for (uint i = 0; i < Steps; ++i)
      *reinterpret_cast<device char2 *>(codes + cell + 8 * (first + i)) = state_code(stored[i], float(scale));
    if (at.fn == 0) scales[(cell + 8 * first) / SPLASH_STATE_CODEC_BLOCK] = scale;
  }
}

#define DELTA_FOLD_KERNEL(Name, State, Exact)                                                                        \
  kernel void Name(device const uchar *state [[buffer(0)]], device uchar *fold [[buffer(1)]],                       \
                   device uchar *tapes [[buffer(2)]], device const uint *retained_rows [[buffer(3)]],                \
                   constant GDNFoldParams &params [[buffer(4)]], DELTA_DECODE_THREADS) {                             \
    delta_fold<State, Exact>(state, fold, tapes, retained_rows[0], params, group, simd_group, lane);                 \
  }
DELTA_FOLD_KERNEL(delta_product_fold, float, false)
DELTA_FOLD_KERNEL(delta_product_fold_bf16_state, bfloat, false)
DELTA_FOLD_KERNEL(delta_product_fold_exact, float, true)
DELTA_FOLD_KERNEL(delta_product_fold_exact_bf16_state, bfloat, true)
