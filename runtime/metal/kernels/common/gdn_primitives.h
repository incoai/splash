#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/verify_tree.h"

// The convolution inputs before a command's first row: at(r, c) is channel c of row r of the state that the `consumed`
// rows leave. `path`, a row mask, gives their order.
struct GdnConvHistory {
  device const bfloat *row_of[SPLASH_GDN_CONVOLUTION_TAPS - 1];

  bfloat at(uint row, uint channel) const { return row_of[row][channel]; }
};

inline GdnConvHistory gdn_conv_history(device const bfloat *carried, device const bfloat *rows, uint conv_dim,
                                       uint rows_width, uint consumed, uint path) {
  constexpr uint Carried = SPLASH_GDN_CONVOLUTION_TAPS - 1;
  GdnConvHistory history;
  for (uint row = 0; row < Carried; ++row) {
    const uint source = consumed + row;
    history.row_of[row] = source < Carried ? carried + source * conv_dim
                                           : rows + splash_path_row(path, source - Carried) * rows_width;
  }
  return history;
}

// The rows at a token's taps, its own the last. The token is at `depth` of a path; path_rows[tap] is the command's row
// at position depth + tap, and positions before the command come from the history.
struct GdnConvTaps {
  device const bfloat *row_of[SPLASH_GDN_CONVOLUTION_TAPS];
};

inline GdnConvTaps gdn_conv_taps(device const bfloat *packed, uint packed_width, GdnConvHistory history, uint depth,
                                 thread const uint (&path_rows)[SPLASH_GDN_CONVOLUTION_TAPS]) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS, Carried = Taps - 1;
  GdnConvTaps taps;
  for (uint tap = 0; tap < Taps; ++tap) {
    const uint position = depth + tap;
    taps.row_of[tap] = position < Carried ? history.row_of[position] : packed + path_rows[tap] * packed_width;
  }
  return taps;
}

// The convolution inputs of a run of a prompt's rows: the rows a state cell carries, then the run's.
struct GdnConvRows {
  device const bfloat *carried, *packed;
  uint conv_dim, packed_width, tokens;

  // Past the run's end its last row, for kernels that take whole blocks.
  device const bfloat *at(uint row) const {
    constexpr uint Carried = SPLASH_GDN_CONVOLUTION_TAPS - 1;
    return row < Carried ? carried + row * conv_dim
                         : packed + ulong(min(row - Carried, tokens - 1)) * packed_width;
  }
  GdnConvTaps taps(uint token) const {
    GdnConvTaps taps;
    for (uint tap = 0; tap < SPLASH_GDN_CONVOLUTION_TAPS; ++tap)
      taps.row_of[tap] = at(token + tap);
    return taps;
  }
};

// Causal convolution of one channel, rounded to bf16 before the SiLU.
inline bfloat gdn_conv_silu(GdnConvTaps taps, device const bfloat *conv_weights, uint channel) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  float value = 0.0f;
  for (uint tap = 0; tap < Taps; ++tap)
    value += float(taps.row_of[tap][channel]) * float(conv_weights[channel * Taps + tap]);
  value = float(bfloat(value));
  return bfloat(splash_silu(value));
}

// The same of N consecutive tokens of a run, from `token` on: the same bits, widened.
template <uint N>
inline vec<float, N> gdn_conv_tokens(GdnConvRows rows, float4 weights, uint channel, uint token) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  float inputs[N + Taps - 1];
#pragma clang loop unroll(full)
  for (uint row = 0; row < N + Taps - 1; ++row)
    inputs[row] = float(rows.at(token + row)[channel]);
  vec<float, N> value = 0.0f;
#pragma clang loop unroll(full)
  for (uint tap = 0; tap < Taps; ++tap) {
    vec<float, N> taken;
#pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i)
      taken[i] = inputs[tap + i];
    value += taken * weights[tap];
  }
  value = vec<float, N>(vec<bfloat, N>(value));
  return vec<float, N>(vec<bfloat, N>(splash_silu(value)));
}

// beta = sigmoid(b), decay = exp(a_scale * softplus(bf16(a + dt_bias))), the softplus rounded to bf16 as the
// reference does.
struct GdnGates {
  bfloat beta;
  float decay;
};

inline GdnGates gdn_gates(device const bfloat *packed_row,
                          device const bfloat *dt_bias,
                          device const float *a_scale, uint b_offset,
                          uint a_offset, uint head) {
  float b = float(packed_row[b_offset + head]);
  GdnGates gates;
  gates.beta = bfloat(splash_sigmoid(b));
  bfloat x = bfloat(float(packed_row[a_offset + head]) + float(dt_bias[head]));
  float xf = float(x);
  bfloat softplus =
      bfloat(max(xf, 0.0f) +
             fast::log2(1.0f + fast::exp2(-1.44269504089f * abs(xf))) *
                 0.69314718056f);
  gates.decay = fast::exp(a_scale[head] * float(softplus));
  return gates;
}

// Where value head `head` lies in the GDN output. `tiled` is llama.cpp's GGUF order, which puts value head j of every
// key head next to each other.
template <uint KeyHeads, uint ValueHeads>
inline uint gdn_output_head(uint head, bool tiled) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  return tiled ? (head % HeadsPerKey) * KeyHeads + head / HeadsPerKey : head;
}
template <uint KeyHeads, uint ValueHeads>
inline uint gdn_value_head(uint output, bool tiled) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  return tiled ? output % KeyHeads * HeadsPerKey + output / KeyHeads : output;
}

// The gated RMSNorm of a value head's 128 dimensions by one simdgroup, four a lane in any split. `column` holds the
// lane's dimensions lane + 32 i, so that prompt and decode sum the squares in one order. Qwen3.5 gates by silu(z), the
// Qwen4 architecture by sigmoid(z).
inline bfloat4 gdn_gated_norm(float4 column, float4 value, float4 weight, float4 z, bool sigmoid_gate) {
#pragma clang fp reassociate(off)
  const float4 squares = simd_sum(column * column);
  const float inverse = rsqrt((((0.0f + squares.x) + squares.y) + squares.z + squares.w) / 128 + kRmsEpsilon);
  const bfloat4 normalized = bfloat4((value * inverse) * weight);
  return bfloat4((float4(normalized) * (sigmoid_gate ? float4(1.0f) : z)) / (1.0f + fast::exp2(-1.44269504089f * z)));
}
