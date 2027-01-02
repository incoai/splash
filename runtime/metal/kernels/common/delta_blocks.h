#pragma once

#include "metal/kernels/common/delta_product.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>
using namespace metal;

// A prompt's delta product in blocks of its tokens, whose updates are a block's steps: three matrix products and a
// triangular solve. A Path gives the products, the solution's form and the scan. Includers must set `#pragma clang fp
// reassociate(off)`, which the decays' product needs to keep what it rounds off.

constant constexpr uint kBlockTokens = DELTA_PRODUCT_BLOCK_TOKENS, kBlockSteps = kBlockTokens * kUpdates,
                        kBlockColumns = kBlockSteps + kBlockTokens;
// Of a threadgroup, whether it solves or scans.
constant constexpr uint kBlockSimdgroups = 4;
static_assert(kBlockSimdgroups == 1 + kUpdates, "a simdgroup takes a token's query or the key of an update");
static_assert(kBlockSimdgroups * 16 == kBlockColumns, "a simdgroup multiplies sixteen of a block's vectors");

// A head's block, zeros past the prompt's last token. Its columns are its steps, with their keys, then its tokens, with
// their queries. With S the state before it, A_c the decay to the end of column c's token and r_s = v_s - A_s S k_s,
// column c of the solution weighs the r_s into u_c: the block adds u_c k_c' for each step to A S, and token t's output
// is A_t S q_t + u_(steps + t).
template <class Solution> struct DeltaBlock {
  bfloat vectors[kBlockColumns][kKey];
  bfloat values[kBlockSteps][kValue];
  float decays[kBlockColumns];
  // What the last decay rounds off, carried from block to block: the same rounding in each would add up.
  float decay_rest, padding[3];
  Solution solution;

  // Of N steps from `step` on, a state row's values.
  template <uint N> vec<float, N> row_values(uint step, uint row) const device {
    vec<float, N> of;
#pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) of[i] = float(values[step + i][row]);
    return of;
  }
};

// The solve goes by tiles of eight steps, and of eight columns.
constant constexpr ushort kSolveTiles = kBlockSteps / 8;
struct DeltaSolveScratch {
  // Row c's products with the keys of the steps up to its token, decayed since their tokens.
  float4 products[kBlockColumns][kBlockSteps / 4];
  // [t][s] is the decay from the end of token s to that of token t, zero where t comes first.
  float decays[kBlockTokens][kBlockTokens];
  float betas[kBlockSteps];
  // The inverses of the triangle's diagonal tiles, a column a row.
  float4 inverses[kSolveTiles][8][2];
};

// The token of column c, and how many tiles of steps the columns of tile m reach back over.
inline ushort delta_token(ushort c) { return c < kBlockSteps ? c / kUpdates : c - kBlockSteps; }
inline ushort delta_reach(ushort m) { return m < kSolveTiles ? m + 1 : (m - kSolveTiles + 1) * kUpdates; }

// write(t, values) with the convolution of C adjacent channels for each token of a block. Each input is loaded once.
template <uint C, class Write>
inline void delta_conv_block(GdnConvRows rows, device const bfloat *conv_weights, uint channel, uint first,
                             Write write) {
  constexpr uint Inputs = kBlockTokens + SPLASH_GDN_CONVOLUTION_TAPS - 1;
  const DeltaFilters<C> filters(conv_weights, channel);
  vec<float, C> inputs[Inputs];
#pragma clang loop unroll(full)
  for (uint row = 0; row < Inputs; ++row) inputs[row] = delta_channels<C>(rows.at(first + row), channel);
#pragma clang loop unroll(full)
  for (uint t = 0; t < kBlockTokens; ++t) write(t, filters(inputs + t));
}

// With W the decayed products of keys k_t . k_s, s < t, the updates are u = (1 / beta + W)^-1 r. The solution's columns
// are this inverse's rows, then the queries' decayed products times it: each tile of eight by itself, from its last
// tile of steps to the first. The triangle's diagonal tiles are inverted by substitution, which divides by no beta.
template <class Path>
inline void delta_solve_block(threadgroup DeltaSolveScratch &scratch, device typename Path::Solution &solution,
                              ushort simd_group, ushort lane) {
  if (const ushort index = 32 * simd_group + lane; index < kBlockSteps) {
    const ushort tile = index / 8, column = index % 8;
    float4 low = 0.0f, high = 0.0f;
#pragma clang loop unroll(full)
    for (ushort t = 0; t < 8; ++t) {
      threadgroup const float4 *w = scratch.products[8 * tile + t] + 2 * tile;
      float memory = t ? dot(w[0], low) : 0.0f;
      if (t > 4) memory += dot(w[1], high);
      const float update = scratch.betas[8 * tile + t] * ((column == t ? 1.0f : 0.0f) - memory);
      if (t < 4) low[t] = update;
      else high[t - 4] = update;
    }
    scratch.inverses[tile][column][0] = low;
    scratch.inverses[tile][column][1] = high;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const auto product = [&](ushort m, ushort n) {
    return reinterpret_cast<threadgroup const float2 *>(scratch.products[8 * m + at.fm] + 2 * n)[at.fn / 2];
  };
  const auto inverse = [&](ushort n) {
    threadgroup const auto &rows = scratch.inverses[n];
    return float2(rows[at.fn][at.fm / 4][at.fm % 4], rows[at.fn + 1][at.fm / 4][at.fm % 4]);
  };
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 2; ++i) {
    // Pairs long columns with short ones.
    const ushort m = i ? kBlockColumns / 8 - 1 - simd_group : simd_group, reach = delta_reach(m);
    const bool queries = m >= kSolveTiles;
    float2 solved[kSolveTiles] = {};
#pragma clang loop unroll(full)
    for (short n = kSolveTiles - 1; n >= 0; --n) {
      if (n >= reach) continue;
      float2 right = queries ? product(m, n) : 0.0f;
#pragma clang loop unroll(full)
      for (short k = n + 1; k < kSolveTiles; ++k)
        if (k < reach) sgmatrix::mma_acc<float>(right, -solved[k], product(k, n));
      if (m == n) solved[n] = inverse(n);
      else sgmatrix::mma_acc<float>(solved[n], right, inverse(n));
    }
    if (!queries) {
      const float end = scratch.decays[kBlockTokens - 1][(8 * m + at.fm) / kUpdates];
#pragma clang loop unroll(full)
      for (ushort n = 0; n < kSolveTiles; ++n) solved[n] *= end;
    }
    Path::store(solved, solution, m, at);
  }
}

// The decays between a block's tokens and from its start, of which lane t holds token t's own.
template <class Block>
inline void delta_block_decays(float decay, device Block &block, threadgroup DeltaSolveScratch &scratch, ushort lane) {
  float reached = 1.0f, rest = 0.0f, since = 1.0f;
#pragma clang loop unroll(full)
  for (ushort t = 0; t < kBlockTokens; ++t) {
    const float d = simd_broadcast(decay, t);
    const float product = reached * d, error = fma(rest, d, fma(reached, d, -product));
    reached = product + error;
    rest = error - (reached - product);
    if (lane != t) continue;
    block.decays[kBlockSteps + t] = reached;
#pragma clang loop unroll(full)
    for (ushort update = 0; update < kUpdates; ++update) block.decays[t * kUpdates + update] = reached;
  }
  if (lane == 0) block.decay_rest = rest;
#pragma clang loop unroll(full)
  for (short t = kBlockTokens - 1; t >= 0; --t) {
    const float d = simd_broadcast(decay, ushort(t));
    if (lane < kBlockTokens) scratch.decays[lane][t] = t <= short(lane) ? since : 0.0f;
    if (t <= short(lane)) since *= d;
  }
}

// Solves a head's block of the prompt's tokens from `first` on. The first simdgroup takes the queries, each other one
// the keys and values of an update. The prompt's first block also writes the convolution rows the prompt leaves.
template <class Path>
inline void delta_prepare_block(GdnConvRows rows, device const bfloat *conv_weights, device bfloat *conv_out,
                                device const float *rates, device const float *time_bias,
                                device DeltaBlock<typename Path::Solution> &block,
                                threadgroup DeltaSolveScratch &scratch, uint head, uint first, ushort simd_group,
                                ushort lane) {
  const bool query = simd_group == 0;
  const uint update = query ? 0 : simd_group - 1;
  delta_conv_block<4>(rows, conv_weights,
                      (query ? delta_query_channel(head) : delta_key_channel(head, update)) + 4 * lane, first,
                      [&](uint t, bfloat4 values) {
                        const uint column = query ? kBlockSteps + t : t * kUpdates + update;
                        reinterpret_cast<device bfloat4 *>(block.vectors[column])[lane] =
                            select(bfloat4(0.0bf), delta_normalize(float4(values), query), first + t < rows.tokens);
                      });
  if (!query)
    delta_conv_block<2>(rows, conv_weights, delta_value_channel(head, update) + 2 * lane, first,
                        [&](uint t, bfloat2 values) {
                          reinterpret_cast<device bfloat2 *>(block.values[t * kUpdates + update])[lane] =
                              select(bfloat2(0.0bf), values, first + t < rows.tokens);
                        });
  // Past the prompt's last token none decays or writes.
  const uint token = lane % kBlockTokens;
  const bool live = first + token < rows.tokens;
  device const bfloat *packed_row = rows.packed + ulong(first + token) * kPackedWidth;
  if (query) delta_block_decays(live ? delta_decay(packed_row, time_bias, rates, head) : 1.0f, block, scratch, lane);
  else scratch.betas[token * kUpdates + update] = live ? delta_beta(packed_row, head, update) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  Path::products(block, scratch, simd_group, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  delta_solve_block<Path>(scratch, block.solution, simd_group, lane);
  if (first) return;
  delta_each_channel(head, 32 * simd_group + lane, 32 * kBlockSimdgroups, [&](uint channel) {
    for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row)
      conv_out[row * kChannels + channel] = rows.at(rows.tokens + row)[channel];
  });
}

// The decay to a block's end, with what it and the blocks before it (`carry`) rounded off, and what it leaves for the
// next block to carry. Both scans must take it from here, so that they carry their decays alike.
struct DeltaBlockDecay {
  float decay, carry;
};
template <class Block> inline DeltaBlockDecay delta_block_decay(device const Block &block, float carry) {
  const float end = block.decays[kBlockColumns - 1], rest = block.decay_rest + carry * end, decayed = end + rest;
  return {decayed, decayed > 0.0f ? (rest - (decayed - end)) / decayed : 0.0f};
}

// A threadgroup solves a block or scans a head's rows of the state through a run.
template <class Path> union DeltaScratch {
  DeltaSolveScratch solve;
  typename Path::Exchange exchange;
};

// Scans a run while it solves the next, so that waiting for products and for memory overlap. Grid: a head's groups of
// state rows if there is a run to scan, then the heads by the next run's blocks. Runs lie in the scratch's halves by
// turns.
#define DELTA_BLOCKS_KERNEL(Name, Path, State)                                                                        \
  kernel void Name(device const bfloat *packed [[buffer(0)]], device const bfloat *conv_weights [[buffer(1)]],        \
                   device const bfloat *conv_in [[buffer(2)]], device bfloat *conv_out [[buffer(3)]],                 \
                   device const float *rates [[buffer(4)]], device const float *time_bias [[buffer(5)]],              \
                   device DeltaBlock<Path::Solution> *blocks [[buffer(6)]],                                           \
                   device const State *state_in [[buffer(7)]], device State *state_out [[buffer(8)]],                 \
                   device bfloat *output [[buffer(9)]], constant DeltaProductPrefillParams &params [[buffer(10)]],    \
                   uint group [[threadgroup_position_in_grid]],                                                       \
                   ushort simd_group [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    static_assert(sizeof(DeltaBlock<Path::Solution>) <= DELTA_PRODUCT_BLOCK_BYTES, "the scratch holds the blocks");   \
    constexpr uint Run = DELTA_PRODUCT_RUN_TOKENS, HeadGroups = kValue / Path::GroupRows;                             \
    threadgroup DeltaScratch<Path> scratch;                                                                           \
    const uint scans = params.first ? kHeads * HeadGroups : 0;                                                        \
    const auto head_block = [&](uint token, uint head) {                                                              \
      return blocks + token % (2 * Run) / kBlockTokens * kHeads + head;                                               \
    };                                                                                                                \
    if (group < scans) {                                                                                              \
      const uint head = group / HeadGroups, first = params.first - Run;                                               \
      Path::scan(min(params.tokens - first, Run), head_block(first, head), state_in, state_out,                       \
                 output + ulong(first) * (kHeads * kValue), scratch.exchange, head,                                   \
                 group % HeadGroups * Path::GroupRows, simd_group, lane);                                             \
    } else {                                                                                                          \
      const uint head = (group - scans) % kHeads, first = params.first + (group - scans) / kHeads * kBlockTokens;     \
      delta_prepare_block<Path>({conv_in, packed, kChannels, kPackedWidth, params.tokens}, conv_weights, conv_out,    \
                                rates, time_bias, *head_block(first, head), scratch.solve, head, first, simd_group,   \
                                lane);                                                                                \
    }                                                                                                                 \
  }
