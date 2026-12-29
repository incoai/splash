#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>
using namespace metal;

// Solves a prompt's GDN layer in blocks. A Path gives the products and the solution's form. Includers must set
// `#pragma clang fp reassociate(off)`, which the decays' product needs to keep what it rounds off.

constant constexpr uint kGdnBlockRows = SPLASH_GDN_BLOCK_ROWS;
constant constexpr ushort kGdnTileRows = 8, kGdnPrepareSimdgroups = 4;
static_assert(kGdnBlockRows == 2 * kGdnTileRows, "a block's coefficients are solved in two tiles of rows");

// A block's products: [0][t][s] is k_t . k_s, [1][t][s] q_t . k_s, of the keys and queries as they are held.
using GdnBlockProducts = float4[2][kGdnBlockRows][kGdnBlockRows / 4];

// What the held keys, [0], and queries, [1], leave of their lengths.
using GdnBlockLengths = float4[2][kGdnBlockRows / 4];

// Of a value head: the products weighted by the decays between their tokens, the inverses of the triangle's two
// diagonal tiles, a column a row, and each token's decay to the block's end times its key's length.
struct GdnSolveScratch {
  float4 weighted[2][kGdnBlockRows][kGdnBlockRows / 4];
  float4 inverse[2][kGdnTileRows][kGdnTileRows / 4];
  float ends[kGdnBlockRows];
};

// A lane's share of the transpose of a lower triangular matrix of a block's tokens: tile_mn has the residuals of
// tokens 8m on in its rows, tokens 8n on in its columns.
struct GdnTiles {
  float2 tile00, tile01, tile11;
};

// The updates are U r, U = [U11 0; -U22 W21 U11  U22] the inverse of 1 / beta + W, W the decayed k_t . k_s, s < t: by
// substitution U11 and U22, which divides by no beta. C is U decayed to the block's end, Y the decayed q_t . k_s by U.
template <class Path>
inline void gdn_solve_head(threadgroup const GdnBlockProducts &products, threadgroup const GdnBlockLengths &lengths,
                           float2 gates, threadgroup GdnSolveScratch &scratch,
                           device typename Path::Solution &solution, ushort lane) {
  constexpr ushort Block = kGdnBlockRows, Tile = kGdnTileRows;
  const auto length = [&](ushort part, ushort t) {
    return reinterpret_cast<threadgroup const float *>(lengths[part])[t];
  };
  float reached = 1.0f, rest = 0.0f;
#pragma clang loop unroll(full)
  for (ushort t = 0; t < Block; ++t) {
    const float d = simd_broadcast(gates.x, t);
    const float product = reached * d, error = fma(rest, d, fma(reached, d, -product));
    reached = product + error;
    rest = error - (reached - product);
    if (lane == t) {
      device float *decays = solution.decays + t / 4 * 8 + t % 4;
      decays[0] = reached * length(0, t);
      decays[4] = reached * length(1, t);
    }
  }
  if (lane == 0) {
    solution.decay = reached;
    solution.decay_rest = rest;
  }

  const ushort part = lane / Block, row = lane % Block;
  float since = 1.0f, end = 1.0f;
#pragma clang loop unroll(full)
  for (short quad = Block / 4 - 1; quad >= 0; --quad) {
    float4 weights = products[part][row][quad] * (length(part, row) * lengths[0][quad]), ends;
#pragma clang loop unroll(full)
    for (short i = 3; i >= 0; --i) {
      const ushort s = 4 * quad + i;
      const float d = simd_broadcast(gates.x, s);
      weights[i] = s <= row ? weights[i] * since : 0.0f;
      since = s <= row ? since * d : since;
      ends[i] = end;
      end *= d;
    }
    scratch.weighted[part][row][quad] = weights;
    if (lane == 0) *reinterpret_cast<threadgroup float4 *>(scratch.ends + 4 * quad) = ends * lengths[0][quad];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Column `column` of the inverse of diagonal tile `tile`.
  const ushort tile = lane / Tile % 2, column = lane % Tile;
  float4 low = 0.0f, high = 0.0f;
#pragma clang loop unroll(full)
  for (ushort t = 0; t < Tile; ++t) {
    threadgroup const float4 *w = scratch.weighted[0][Tile * tile + t] + 2 * tile;
    float memory = t ? dot(w[0], low) : 0.0f;
    if (t > 4) memory += dot(w[1], high);
    const float update = simd_shuffle(gates.y, ushort(Tile * tile + t)) * ((column == t ? 1.0f : 0.0f) - memory);
    if (t < 4) low[t] = update;
    else high[t - 4] = update;
  }
  if (lane < 2 * Tile) {
    scratch.inverse[tile][column][0] = low;
    scratch.inverse[tile][column][1] = high;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // The transposes of the tiles, whose products come in the other order.
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const auto weighted = [&](ushort part, ushort n, ushort m) {
    const auto element = [&](ushort t) {
      return reinterpret_cast<threadgroup const float *>(scratch.weighted[part][Tile * n + t])[Tile * m + at.fm];
    };
    return float2(element(at.fn), element(at.fn + 1));
  };
  const auto inverse = [&](ushort tile) {
    return *reinterpret_cast<threadgroup const float2 *>(
        reinterpret_cast<threadgroup const float *>(scratch.inverse[tile][at.fm]) + at.fn);
  };
  GdnTiles updates{inverse(0), 0.0f, inverse(1)}, outputs{0.0f, 0.0f, 0.0f};
  float2 between = 0.0f;
  sgmatrix::mma_acc<float>(between, weighted(0, 1, 0), updates.tile11);
  sgmatrix::mma_acc<float>(updates.tile01, -updates.tile00, between);
  sgmatrix::mma_acc<float>(outputs.tile00, updates.tile00, weighted(1, 0, 0));
  sgmatrix::mma_acc<float>(outputs.tile11, updates.tile11, weighted(1, 1, 1));
  sgmatrix::mma_acc<float>(outputs.tile01, updates.tile00, weighted(1, 1, 0));
  sgmatrix::mma_acc<float>(outputs.tile01, updates.tile01, weighted(1, 1, 1));
  threadgroup const float2 *ends = reinterpret_cast<threadgroup const float2 *>(scratch.ends + at.fn);
  updates.tile00 *= ends[0];
  updates.tile01 *= ends[Tile / 2];
  updates.tile11 *= ends[Tile / 2];
  Path::store(updates, outputs, solution, at);
}

template <uint KeyHeads, uint ValueHeads>
inline GdnConvRows gdn_conv_rows(device const bfloat *conv_in, device const bfloat *packed,
                                 constant GDNPrefillParams &params) {
  return {conv_in, packed, (2 * KeyHeads + ValueHeads) * 128, params.packed_width, params.tokens};
}

// Block group.y of key head group.x. The squares add up in prefill_gdn_prepare's order, so that the keys are the same
// bits. The first block also writes the convolution rows the run leaves.
template <uint KeyHeads, uint ValueHeads, class Path>
inline void gdn_prepare_block(GdnConvRows rows, device const bfloat *conv_weights, device bfloat *conv_out,
                              device bfloat *blocks, device const float *a_scale, device const bfloat *dt_bias,
                              device typename Path::Solution *solutions, threadgroup bfloat *keys,
                              threadgroup GdnBlockProducts &products, threadgroup GdnBlockLengths &lengths,
                              threadgroup GdnSolveScratch *scratch, uint2 group, ushort simd_group, ushort lane) {
  constexpr uint HeadDim = 128, HeadsPerKey = ValueHeads / KeyHeads, KeyWidth = KeyHeads * HeadDim;
  constexpr uint ConvDim = 2 * KeyWidth + ValueHeads * HeadDim, BOffset = ConvDim + ValueHeads * HeadDim;
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS, Tokens = kGdnBlockRows / kGdnPrepareSimdgroups;
  static_assert(HeadsPerKey <= kGdnPrepareSimdgroups, "a simdgroup solves a value head");
  const uint key_head = group.x, first = group.y * kGdnBlockRows, head = key_head * HeadsPerKey + simd_group;
  device bfloat *block = blocks + (ulong(group.y) * KeyHeads + key_head) * (SPLASH_GDN_KEY_BLOCK_BYTES / 2);
  const bool solves = simd_group < HeadsPerKey;
  // (decay, beta) of token `lane`: past the run's last one none decays or writes.
  float2 gates(1.0f, 0.0f);
  if (solves && lane < kGdnBlockRows && first + lane < rows.tokens) {
    const GdnGates of = gdn_gates(rows.packed + ulong(first + lane) * rows.packed_width, dt_bias, a_scale, BOffset,
                                  BOffset + ValueHeads, head);
    gates = float2(of.decay, float(of.beta));
  }
  const uint start = simd_group * Tokens;
#pragma clang loop unroll(full)
  for (uint part = 0; part < 2; ++part) {
    // The packed rows hold the queries' channels before the keys'.
    const uint channel = (part ? 0 : KeyWidth) + key_head * HeadDim + lane;
    // values[i][t] is of token t and column lane + 32 i, a channel at a time: under shader validation macOS 26
    // miscompiles the weights of four side by side.
    float4 values[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      const float4 weights =
          float4(*reinterpret_cast<device const bfloat4 *>(conv_weights + (channel + 32 * i) * Taps));
      values[i] = gdn_conv_tokens<Tokens>(rows, weights, channel + 32 * i, first + start);
    }
#pragma clang loop unroll(full)
    for (uint t = 0; t < Tokens; ++t) {
      const float4 value(values[0][t], values[1][t], values[2][t], values[3][t]), sums = simd_sum(value * value);
      const GdnLength length = gdn_qk_scale(sums.x + sums.y + sums.z + sums.w, part);
      bfloat4 held = bfloat4(value * length.power);
      if (first + start + t >= rows.tokens) held = bfloat4(bfloat(0.0f));
      if (lane == 0) reinterpret_cast<threadgroup float *>(lengths[part])[start + t] = length.rest;
      const uint at = (part * kGdnBlockRows + start + t) * HeadDim + lane;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4; ++i) block[at + 32 * i] = keys[at + 32 * i] = held[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Path::products(keys, products, simd_group, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (solves)
    gdn_solve_head<Path>(products, lengths, gates, scratch[simd_group], solutions[group.y * ValueHeads + head], lane);
  if (group.y) return;
  for (uint row = 0; row < Taps - 1; ++row) {
    device const bfloat *left = rows.at(rows.tokens + row);
    for (uint of = 0; of < HeadsPerKey + 2; ++of) {
      const uint channel = (of < 2 ? of * KeyWidth + key_head * HeadDim
                                   : 2 * KeyWidth + (key_head * HeadsPerKey + of - 2) * HeadDim) +
                           32 * simd_group + lane;
      conv_out[row * ConvDim + channel] = left[channel];
    }
  }
}

// Grid: the key heads by the run's blocks, a threadgroup of kGdnPrepareSimdgroups simdgroups each.
#define GDN_PREPARE_BLOCKS_KERNEL(Name, KeyHeads, ValueHeads, Path)                                                \
  kernel void Name(device const bfloat *packed [[buffer(0)]], device const bfloat *conv_weights [[buffer(1)]],     \
                   device const bfloat *conv_in [[buffer(2)]], device bfloat *conv_out [[buffer(3)]],              \
                   device bfloat *blocks [[buffer(4)]], device const float *a_scale [[buffer(5)]],                 \
                   device const bfloat *dt_bias [[buffer(6)]], device Path::Solution *solutions [[buffer(7)]],     \
                   constant GDNPrefillParams &params [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],  \
                   ushort simd_group [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup bfloat keys[SPLASH_GDN_KEY_BLOCK_BYTES / 2];                                           \
    threadgroup GdnBlockProducts products;                                                                         \
    threadgroup GdnBlockLengths lengths;                                                                           \
    threadgroup GdnSolveScratch scratch[ValueHeads / KeyHeads];                                                    \
    gdn_prepare_block<KeyHeads, ValueHeads, Path>(                                                                 \
        gdn_conv_rows<KeyHeads, ValueHeads>(conv_in, packed, params), conv_weights, conv_out, blocks, a_scale,     \
        dt_bias, solutions, keys, products, lengths, scratch, group, simd_group, lane);                            \
  }

// The decay to a block's end, with what it and the blocks before it (`carry`) rounded off, and what it leaves for the
// next block to carry. Both scans must take it from here, so that they carry their decays alike.
struct GdnBlockDecay {
  float decay, carry;
};
template <class Solution> inline GdnBlockDecay gdn_block_decay(device const Solution &solution, float carry) {
  const float end = solution.decay, rest = solution.decay_rest + carry * end, decayed = end + rest;
  return {decayed, decayed > 0.0f ? (rest - (decayed - end)) / decayed : 0.0f};
}
