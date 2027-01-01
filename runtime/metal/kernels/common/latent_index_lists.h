#pragma once

#include "metal/abi/LatentIndexLists.h"
#include "metal/kernels/common/latent_store.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>

using namespace metal;

// A row's index scores, its selected groups and its key list by threadgroups that wait for no other
// (metal/abi/LatentIndexLists.h): each scores tiles of LATENT_INDEX_TILE columns as latent_index_tiles.metal
// score_tiles does, and the row's last one to arrive (common/split_reduce.h) selects from the scores all of them
// stored.
//
// The scores' only sums that round, over the heads, keep that kernel's order and statement, and its math mode, Metal's
// default: a file that forbids regrouping includes this one before it says so. All else is of integers.
namespace latent_lists {

constant constexpr uint kDim = LATENT_INDEX_DIM;
constant constexpr uint kHeads = LATENT_INDEX_MAX_HEADS;
constant constexpr uint kTile = LATENT_INDEX_TILE;
constant constexpr uint kSimdgroups = LATENT_LISTS_SIMDGROUPS;
constant constexpr uint kStep = 64;   // values of a vector eight MMAs multiply
constant constexpr uint kSteps = kDim / kStep;
constant constexpr uint kHeadBlocks = kHeads / 8;
static_assert(kSteps * kStep == kDim && kHeadBlocks <= kSimdgroups, "simdgroup s checks head block s");
constant constexpr uint kNoScore = 0xFF800000u;   // -inf

// The words of threadgroup memory the scores need, and the selection.
constant constexpr uint kDots = kSimdgroups * kTile * kHeads, kRowWeights = kSimdgroups * kHeads;
constant constexpr uint kSpans = kHeads + kSimdgroups * kTile;
constant constexpr uint kBinBits = 10, kBins = 1u << kBinBits;
template <uint Threads> constant constexpr uint kShares = 6 * Threads / 32;
constant constexpr uint kLists = 2 * LATENT_LISTS_SELECTED;

// ---- The scores, as in latent_index_tiles.metal, which says why they are exact.

constant constexpr uint kExactSpan = 14;
constant constexpr uint kNoSpan = 64;   // of a vector on no such grid, above every sum that passes
constant constexpr uint kLowestExponent = 80, kHighestExponent = 174;

// Value i of a run of eight bf16 values.
inline float run_value(uint4 run, uint i) { return float(as_type<bfloat2>(run[i / 2])[i % 2]); }

// What a lane saw of a vector's runs, as bf16 bits: the highest magnitudes, and the highest of the magnitudes'
// negatives, which the lowest nonzero one has.
struct Seen {
  ushort4 high, low;
  uint4 bits;
};
inline void see(uint4 run, thread Seen &seen) {
  const uint4 magnitudes = run & 0x7FFF7FFFu;
  const ushort4 a = as_type<ushort4>(magnitudes.xy), b = as_type<ushort4>(magnitudes.zw);
  seen.high = max(seen.high, max(a, b));
  seen.low = max(seen.low, max(ushort4(0) - a, ushort4(0) - b));
  seen.bits |= run;
}
// The same of the exponents of the values' lowest set bits: one less where the one mantissa bit is set.
inline void see_bits(uint4 run, thread ushort4 &lowest) {
  const uint4 magnitudes = run & 0x7FFF7FFFu;
  ushort4 a = as_type<ushort4>(magnitudes.xy), b = as_type<ushort4>(magnitudes.zw);
  a -= (a & ushort4(0x40)) << ushort4(1);
  b -= (b & ushort4(0x40)) << ushort4(1);
  lowest = max(lowest, max(ushort4(0) - a, ushort4(0) - b));
}
inline ushort highest_of(ushort4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }
// The highest magnitude, or the top where a mantissa bit below the first is set.
inline ushort grid_high(Seen seen) {
  const uint bits = seen.bits.x | seen.bits.y | seen.bits.z | seen.bits.w;
  return bits & 0x003F003Fu ? ushort(0xFFFF) : highest_of(seen.high);
}
inline uint negative_exponent(ushort negative) { return (0x10000u - uint(negative)) >> 7; }
// The exponents from a vector's highest value to `lowest`, a negative as above, if all of them are normal, far from
// fp32's ends and on the grid.
inline uint span_of(ushort high, ushort low, ushort lowest) {
  if (!high) return 0;
  if ((uint(high) >> 7) > kHighestExponent || negative_exponent(low) < kLowestExponent) return kNoSpan;
  return (uint(high) >> 7) - negative_exponent(lowest);
}

// A tile's keys as a lane multiplies them: its runs of the keys of columns fn and fn + 1, the address of the tile's
// first key and that key's group.
struct TileKeys {
  uint4 runs[kSteps][2];
  ulong address;
  uint first;
};

// The dot product of a head's query with a group's key in the order latent_index.metal sums it. `zero` is 0, which the
// compiler does not know: no regrouping of the sum crosses it.
inline float dot_in_order(device const bfloat *q, device const bfloat *key, uint zero) {
  float sum = 0.0f;
  for (uint d = 0; d < kDim; d += 4) {
    const float4 k = float4(*reinterpret_cast<device const bfloat4 *>(key + d));
    sum += dot(float4(*reinterpret_cast<device const bfloat4 *>(q + d)), k);
    sum = as_type<float>(as_type<uint>(sum) ^ zero);
  }
  return sum;
}

// The keys of scores in their order (latent_index.metal latent_score_key), 0 for -inf and what is no number, and the
// score of a key, -inf of 0.
inline uint4 score_keys(uint4 bits) {
  const uint4 keys = bits ^ (as_type<uint4>(as_type<int4>(bits) >> 31) | 0x80000000u);
  return select(uint4(0), keys, keys - 0x00800000u <= uint4(0xFF000000u));
}
inline uint key_score(uint key) { return key ? key ^ (~as_type<uint>(as_type<int>(key) >> 31) |
                                                      0x80000000u) : kNoScore; }

// Whether a row is live, of the scores and their selection and of its keys.
struct Live {
  bool scores, keys;
};

// Threadgroup g of the row's lists.groups: the scores of its tiles, a simdgroup `passes` of them one after another, and
// with levels above them the highest score of each tile and of each block of tiles. Of a row that is not live it loads
// and does nothing.
inline Live score_tiles(device const bfloat *q, device const float *weights, device const SplashKvPage *pages,
                        device const uint *positions, device coherent(device) float *scores, device const uint *limits,
                        device const uint *kept, device coherent(device) uint *highest,
                        constant LatentListsParams &lists, uint row, uint g, uint lane, uint sg,
                        threadgroup float *row_weights, threadgroup float *dots, threadgroup uint *head_spans,
                        threadgroup uint *key_spans, thread uint &row_position) {
  constant LatentIndexParams &p = lists.scores;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  // What waits for nothing: the row's limits, its weights, its queries (as matrix A, a lane two runs of a head of each
  // block) and, a lane a tile, the page of a tile's keys.
  const uint limit = limits[p.filter.limited || lists.keys.limited ? lists.keys.lane : 0];
  const uint position = positions[row];
  const float weight = weights[ulong(row) * p.heads + lane];
  device const bfloat *row_q = q + ulong(row) * kHeads * kDim;
  uint4 x[kHeadBlocks][kSteps][2];
#pragma unroll
  for (uint b = 0; b < kHeadBlocks; ++b)
#pragma unroll
    for (uint s = 0; s < kSteps; ++s) {
      device const uint4 *runs =
          reinterpret_cast<device const uint4 *>(row_q + (b * 8 + l.fm) * kDim + s * kStep + l.fn * 8);
      x[b][s][0] = runs[0];
      x[b][s][1] = runs[1];
    }
  const uint tiles = (p.stride + kTile - 1) / kTile;
  const uint passes = lists.passes, first = (g * kSimdgroups + sg) * passes;
  const uint tile = first + lane;
  uint block = LATENT_INDEX_NONE;
  if (lane < passes && tile < tiles) {
    block = tile;
    if (p.filter.block) block = kept[ulong(row) * p.filter.list_stride + tile];
  }
  ulong address = 0;
  if (block != LATENT_INDEX_NONE) {
    const uint place = (block * kTile + 1) * p.ratio - 1;
    const SplashKvPage entry = pages[place / SplashKvPageTokens];
    const uint page = splash_kv_page_index(entry);
    // BF16 pages: a region's keys of every page, then their values.
    const ulong values = ulong(p.kv.extent_pages) * SplashKvPageTokens * LATENT_STORE_WIDTH * sizeof(bfloat);
    address = (entry - page) + p.kv.offset + values +
              latent_store_place<LATENT_STORE_WIDTH>(page, place % SplashKvPageTokens) *
                  sizeof(bfloat);
  }
  row_position = position;
  const Live live{!p.filter.limited || p.filter.first + row < limit, !lists.keys.limited || row < limit};
  if (!live.scores) return live;
  const uint reachable = min(p.groups, (position + 1) / p.ratio);
  const uint key_bytes = p.ratio * LATENT_STORE_WIDTH * uint(sizeof(bfloat));
  const uint2 halves = uint2(uint(address), uint(address >> 32));
  // The keys of pass `pass` as matrix B, zeros past the groups the row reaches.
  const auto load = [&](uint pass) __attribute__((always_inline)) {
    TileKeys keys;
    const uint2 base = simd_broadcast(halves, ushort(pass));
    const uint id = simd_broadcast(block, ushort(pass));
    keys.address = (ulong(base.y) << 32) | ulong(base.x);
    keys.first = id == LATENT_INDEX_NONE ? LATENT_INDEX_NONE : id * kTile;
#pragma unroll
    for (uint c = 0; c < 2; ++c) {
      const uint column = l.fn + c;
      const bool inside = keys.first < reachable && keys.first + column < reachable;
      device const uint4 *runs =
          reinterpret_cast<device const uint4 *>(keys.address + ulong(column * key_bytes + l.fm * 16));
#pragma unroll
      for (uint s = 0; s < kSteps; ++s) keys.runs[s][c] = inside ? runs[s * (kStep / 8)] : uint4(0);
    }
    return keys;
  };
  TileKeys next = load(0);
  // Beside them the row's weights, scaled, and what its queries' exponents span: simdgroup s takes head block s, a
  // head's values in the four lanes of its row.
  row_weights[sg * kHeads + lane] = weight * p.weight_scale;
  if (sg < kHeadBlocks) {
    Seen seen{ushort4(0), ushort4(0), uint4(0)};
    ushort4 lowest = ushort4(0);
#pragma unroll
    for (uint b = 0; b < kHeadBlocks; ++b)
      if (b == sg) {
#pragma unroll
        for (uint s = 0; s < kSteps; ++s)
#pragma unroll
          for (uint c = 0; c < 2; ++c) {
            see(x[b][s][c], seen);
            see_bits(x[b][s][c], lowest);
          }
      }
    ushort4 all = ushort4(grid_high(seen), highest_of(seen.low), highest_of(lowest), 0);
    all = max(all, simd_shuffle_xor(all, 1));
    all = max(all, simd_shuffle_xor(all, 8));
    if (l.fn == 0) head_spans[sg * 8 + l.fm] = span_of(all.x, all.y, all.z);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint widest = simd_max(head_spans[lane]);
  const uint count = first < tiles ? min(passes, tiles - first) : 0;
  const uint padded = (tiles + kTile - 1) / kTile * kTile;
  uint block_top = 0;
  for (uint pass = 0; pass < count; ++pass) {
    const TileKeys keys = next;
    if (pass + 1 < count) next = load(pass + 1);
    // What the keys' exponents span, a key's values in the eight lanes of its column.
    {
      Seen seen[2];
#pragma unroll
      for (uint c = 0; c < 2; ++c) {
        seen[c] = Seen{ushort4(0), ushort4(0), uint4(0)};
#pragma unroll
        for (uint s = 0; s < kSteps; ++s) see(keys.runs[s][c], seen[c]);
      }
      ushort4 all = ushort4(grid_high(seen[0]), grid_high(seen[1]), highest_of(seen[0].low), highest_of(seen[1].low));
      all = max(all, simd_shuffle_xor(all, 2));
      all = max(all, simd_shuffle_xor(all, 4));
      all = max(all, simd_shuffle_xor(all, 16));
      if (l.fm == 0) {
        key_spans[sg * kTile + l.fn] = span_of(all.x, all.z, all.z);
        key_spans[sg * kTile + l.fn + 1] = span_of(all.y, all.w, all.w);
      }
    }
    // MMA j of a step multiplies values 8 i + j of its 64 over its index i, so that a lane's operands are runs of eight
    // consecutive values.
    float2 sums[kHeadBlocks];
#pragma unroll
    for (uint b = 0; b < kHeadBlocks; ++b) sums[b] = float2(0.0f);
#pragma unroll
    for (uint s = 0; s < kSteps; ++s)
#pragma unroll
      for (uint j = 0; j < 8; ++j) {
        const float2 key = float2(run_value(keys.runs[s][0], j), run_value(keys.runs[s][1], j));
#pragma unroll
        for (uint b = 0; b < kHeadBlocks; ++b)
          sgmatrix::mma_acc<float>(sums[b], float2(run_value(x[b][s][0], j), run_value(x[b][s][1], j)), key);
      }
#pragma unroll
    for (uint b = 0; b < kHeadBlocks; ++b) {
      dots[(sg * kTile + l.fn) * kHeads + b * 8 + l.fm] = sums[b].x;
      dots[(sg * kTile + l.fn + 1) * kHeads + b * 8 + l.fm] = sums[b].y;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint bits = kNoScore;
    if (lane < kTile) {
      float score = -numeric_limits<float>::infinity();
      if (keys.first < reachable && keys.first + lane < reachable) {
        float head_dots[kHeads];
#pragma unroll
        for (uint h = 0; h < kHeads; ++h) head_dots[h] = dots[(sg * kTile + lane) * kHeads + h];
        const uint key_span = key_spans[sg * kTile + lane];
        if (widest + key_span > kExactSpan) {
          device const bfloat *key = reinterpret_cast<device const bfloat *>(keys.address + ulong(lane * key_bytes));
          for (uint h = 0; h < kHeads; ++h)
            if (head_spans[h] + key_span > kExactSpan) head_dots[h] = dot_in_order(row_q + h * kDim, key, p.heads >> 8);
        }
        score = 0.0f;
        for (uint h = 0; h < kHeads; ++h)
          if (h < p.heads) score += max(head_dots[h], 0.0f) * row_weights[sg * kHeads + h];
      }
      scores[ulong(row) * p.stride + (first + pass) * kTile + lane] = score;
      bits = as_type<uint>(score);
    }
    if (lists.levels) {
      // `passes` are whole blocks where the blocks are read.
      device coherent(device) uint *line = highest + ulong(row) * lists.highest_stride;
      const uint at = first + pass, top = simd_max(score_keys(uint4(bits)).x);
      block_top = max(block_top, top);
      if (lane == 0) line[at] = key_score(top);
      if (lists.levels > 1 && (at % kTile == kTile - 1 || pass + 1 == count)) {
        if (lane == 0) line[padded + at / kTile] = key_score(block_top);
        block_top = 0;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  return live;
}

// ---- The selection of latent_index_tiles.metal select_row by a threadgroup of `Threads` threads, which hold `Runs`
// runs of kTile candidates each.

constant constexpr uint kFirstShift = 16;   // the first bins, 2^26 keys below the highest
constant constexpr uint kRestShift = 32 - kBinBits;   // the bins of every key below those

// The exclusive prefix sum of each thread's `value` in simdgroup and lane order, and the total in `total`.
template <uint Groups>
inline uint scan_shares(uint value, threadgroup uint *shares, uint lane, uint sg, thread uint &total) {
  const uint before = simd_prefix_exclusive_sum(value);
  if (lane == 31) shares[sg] = before + value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint share = lane < Groups ? shares[lane] : 0u;
  total = simd_sum(share);
  return before + simd_sum(lane < sg ? share : 0u);
}

// The best k of `count` candidates, those of the highest scores and of equal ones the first, in the candidates' order:
// write(rank, name, i) of each, i its place in its run, and their number. Candidate run r is run(r) of the source,
// LATENT_INDEX_NONE for none, ascending in r: read(at) gives the source's scores [at, at + 4) as bits, of which it has
// whole runs, and name(run) what `write` gets of the run. The threads' runs hold every candidate.
template <uint Threads, uint Runs, class Run, class Read, class Name, class Write>
inline uint select_best(uint candidates, uint count, uint k, Run run, Read read, Name name, Write write, uint lane,
                        uint sg, threadgroup atomic_uint *bins, threadgroup uint *shares) {
  constexpr uint Groups = Threads / 32, Own = kBins / Threads;
  static_assert(Groups <= 32 && Own * Threads == kBins && Runs * kTile <= 32,
                "a lane reads a simdgroup's share, a thread has whole bins and a word its candidates");
  const uint t = sg * 32 + lane;
  uint names[Runs];
  uint4 keys[2 * Runs];
  {
    uint at[Runs];
    uint4 bits[2 * Runs];
#pragma unroll
    for (uint r = 0; r < Runs; ++r) {
      const uint candidate = t * Runs + r;
      at[r] = candidate < candidates ? run(candidate) : LATENT_INDEX_NONE;
    }
#pragma unroll
    for (uint r = 0; r < Runs; ++r) {
      const bool some = at[r] < (count + kTile - 1) / kTile;
      names[r] = some ? name(at[r]) : LATENT_INDEX_NONE;
      bits[2 * r] = some ? read(at[r] * kTile) : uint4(kNoScore);
      bits[2 * r + 1] = some ? read(at[r] * kTile + 4) : uint4(kNoScore);
    }
#pragma unroll
    for (uint i = 0; i < 2 * Runs; ++i)
      keys[i] = select(uint4(0), score_keys(bits[i]), at[i / 2] * kTile + i % 2 * 4 + uint4(0, 1, 2, 3) < count);
  }
#pragma unroll
  for (uint o = 0; o < Own; ++o) atomic_store_explicit(&bins[t * Own + o], 0u, memory_order_relaxed);
  uint live = 0, top = 0;
#pragma unroll
  for (uint i = 0; i < 2 * Runs; ++i) {
    const uint4 some = select(uint4(0), uint4(1), keys[i] != uint4(0));
    live += some.x + some.y + some.z + some.w;
    top = max(top, max(max(keys[i].x, keys[i].y), max(keys[i].z, keys[i].w)));
  }
  live = simd_sum(live);
  top = simd_max(top);
  if (lane == 0) {
    shares[sg] = live;
    shares[Groups + sg] = top;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total = simd_sum(lane < Groups ? shares[lane] : 0u),
             highest = simd_max(lane < Groups ? shares[Groups + lane] : 0u);
  const bool all = total <= k;
  // The keys at least `base` below the highest and less than base + 2^shift hold the k-th highest: every one above them
  // is among the top k, and of them the first `remaining` by index, all of them unless `ranked`.
  uint base = 0, shift = 0, remaining = k;
  bool ranked = false;
  if (!all) {
    uint width = kBins;
    shift = kFirstShift;
    for (uint pass = 0;; ++pass) {
      threadgroup atomic_uint *now = bins + (pass & 1) * kBins, *next = bins + (~pass & 1) * kBins;
      threadgroup uint *coarse = shares + (2 + (pass & 1)) * Groups;
#pragma unroll
      for (uint i = 0; i < 2 * Runs; ++i) {
        const uint4 below = highest - keys[i], bin = (below - base) >> shift;
#pragma unroll
        for (uint c = 0; c < 4; ++c)
          if (keys[i][c] && below[c] >= base && bin[c] < width)
            atomic_fetch_add_explicit(&now[bin[c]], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint mine = 0;
#pragma unroll
      for (uint o = 0; o < Own; ++o) mine += atomic_load_explicit(&now[t * Own + o], memory_order_relaxed);
      mine = simd_sum(mine);
      if (lane == 0) coarse[sg] = mine;
#pragma unroll
      for (uint o = 0; o < Own; ++o) atomic_store_explicit(&next[t * Own + o], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Every simdgroup finds the k-th's 32 Own bins, then its bin.
      const uint share = lane < Groups ? coarse[lane] : 0u, before = simd_prefix_exclusive_sum(share);
      const bool here = before < remaining && remaining - before <= share;
      if (!simd_any(here)) {
        // Below the first bins, which the bins of all the rest follow.
        remaining -= simd_sum(share);
        base += kBins << shift;
        shift = kRestShift;
        continue;
      }
      const uint chunk = simd_sum(here ? lane : 0u), above = simd_sum(here ? before : 0u);
      const uint own = (chunk * 32 + lane) * Own;
      uint fine[Own], sum = 0;
#pragma unroll
      for (uint o = 0; o < Own; ++o) {
        fine[o] = atomic_load_explicit(&now[own + o], memory_order_relaxed);
        sum += fine[o];
      }
      uint until = above + simd_prefix_exclusive_sum(sum);
      // The k-th's bin, the keys above it and those in it, which one lane has.
      uint found = 0, over = 0, inside = 0;
#pragma unroll
      for (uint o = 0; o < Own; ++o) {
        if (until < remaining && remaining - until <= fine[o]) {
          found = own + o;
          over = until;
          inside = fine[o];
        }
        until += fine[o];
      }
      base += simd_sum(found) << shift;
      remaining -= simd_sum(over);
      ranked = simd_sum(inside) != remaining;
      if (!ranked || !shift) break;
      const uint finer = min(shift, kBinBits);
      width = 1u << finer;
      shift -= finer;
    }
  }
  // In index order: the keys above, and the first `remaining` of those equal.
  uint take = 0, equal = 0;
#pragma unroll
  for (uint i = 0; i < 2 * Runs; ++i) {
    const uint4 below = highest - keys[i];
#pragma unroll
    for (uint c = 0; c < 4; ++c) {
      const uint bit = keys[i][c] ? 1u << (i * 4 + c) : 0u;
      if (all || below[c] < base) take |= bit;
      else if (below[c] - base < (1u << shift)) equal |= bit;
    }
  }
  if (ranked) {
    uint tied;
    uint rank = scan_shares<Groups>(popcount(equal), shares + 4 * Groups, lane, sg, tied);
    uint rest = equal;
    while (rest) {
      const uint lowest = rest & (~rest + 1);
      if (rank >= remaining) equal &= ~lowest;
      ++rank;
      rest &= ~lowest;
    }
  }
  take |= equal;
  uint taken;
  uint at = scan_shares<Groups>(popcount(take), shares + 5 * Groups, lane, sg, taken);
#pragma unroll
  for (uint r = 0; r < Runs; ++r) {
    const uint ids = (take >> (r * kTile)) & 0xFFu;
    if (!ids) continue;
#pragma unroll
    for (uint i = 0; i < kTile; ++i)
      if ((ids >> i) & 1) {
        if (at < k) write(at, names[r], i);
        ++at;
      }
  }
  return min(taken, k);
}

// ---- The key list of latent_norms.metal latent_keys_ahead.

// The entry of a selected group.
inline uint group_key(uint group, constant LatentAttentionKeysParams &p) {
  return p.ratio ? (group + 1) * p.ratio - 1 : group;
}
inline uint window_keys(uint position, constant LatentAttentionKeysParams &p) { return min(p.window, position + 1); }
// The window's entries of a row's list and its count, by `threads` threads, with `total` selected groups past them; no
// keys of a row that is not live.
inline void write_window(device uint *indices, device uint *counts, constant LatentAttentionKeysParams &p, uint row,
                         uint position, bool live, uint total, uint t, uint threads) {
  if (!live) {
    if (t == 0) counts[row] = 0;
    return;
  }
  const uint window = window_keys(position, p);
  device uint *out = indices + ulong(row) * p.key_stride;
  for (uint i = t; i < window; i += threads) {
    const uint key = position + 1 - window + i;
    const uint slot = !p.split ? key % p.ring : key < p.committed ? key % p.ring : p.ring + key - p.committed;
    out[i] = slot | LATENT_ATTENTION_WINDOW_KEY;
  }
  if (t == 0) counts[row] = window + total;
}

// The whole of a threadgroup of LATENT_LISTS_THREADS threads: its scores and, if it is the row's last, the row's
// selection and key list. `bins` are 2 kBins words, `shares` kShares and `listed` kLists, all of which the scores'
// memory may hold: that is read before the arrival's barrier, they are written after.
inline void score_and_list(device const bfloat *q, device const float *weights, device const SplashKvPage *pages,
                           device const uint *positions, device coherent(device) float *scores,
                           device const uint *limits, device const uint *kept, device coherent(device) uint *highest,
                           device uint *selected, device uint *indices, device uint *counts,
                           device atomic_uint *arrivals, constant LatentListsParams &lists, uint row, uint g,
                           uint lane, uint sg, threadgroup float *row_weights, threadgroup float *dots,
                           threadgroup uint *head_spans, threadgroup uint *key_spans, threadgroup atomic_uint *bins,
                           threadgroup uint *shares, threadgroup uint *listed, threadgroup uint *arrival) {
  constexpr uint k = LATENT_LISTS_SELECTED;
  constant LatentIndexParams &p = lists.scores;
  const uint t = sg * 32 + lane;
  uint position = 0;
  const Live live = score_tiles(q, weights, pages, positions, scores, limits, kept, highest, lists, row, g, lane, sg,
                                row_weights, dots, head_spans, key_spans, position);
  device uint *out = selected + ulong(row) * k;
  uint total = 0;
  if (!live.scores) {
    // No scores to wait for: the row's first threadgroup writes its empty lists.
    if (g) return;
  } else {
    if (!split_arrive_last(arrivals + row, lists.groups, t, arrival)) return;
    device coherent(device) const uint *line =
        reinterpret_cast<device coherent(device) const uint *>(scores + ulong(row) * p.stride);
    device coherent(device) const uint *tops = highest + ulong(row) * lists.highest_stride;
    const uint tiles = p.stride / kTile, padded = (tiles + kTile - 1) / kTile * kTile;
    device uint *keys = indices + ulong(row) * lists.keys.key_stride + window_keys(position, lists.keys);
    // Level 0 are the scores, level 1 the tiles' highest and level 2 the blocks'. A level above the scores lists its
    // best runs for the one below.
    uint level = lists.levels;
    const auto source = [&](uint at) __attribute__((always_inline)) {
      device coherent(device) const uint *from = level == 0 ? line : level == 1 ? tops : tops + padded;
      return *reinterpret_cast<device coherent(device) const uint4 *>(from + at);
    };
    const auto columns = [&] { return level == 0 ? p.stride : level == 1 ? tiles : padded / kTile; };
    const auto name = [&](uint run) __attribute__((always_inline)) {
      return level == 0 && p.filter.block ? kept[ulong(row) * p.filter.list_stride + run] : run;
    };
    const auto write = [&](uint rank, uint run, uint i) __attribute__((always_inline)) {
      const uint found = run * kTile + i;
      if (level) {
        listed[(level & 1) * k + rank] = found;
      } else {
        out[rank] = found;
        if (live.keys) keys[rank] = group_key(found, lists.keys);
      }
    };
    total = select_best<LATENT_LISTS_THREADS, LATENT_LISTS_HELD>(
        (columns() + kTile - 1) / kTile, columns(), k, [](uint run) { return run; }, source, name, write, lane, sg,
        bins, shares);
    while (level) {
      threadgroup uint *runs = listed + (level & 1) * k;
      for (uint at = total + t; at < k; at += LATENT_LISTS_THREADS) runs[at] = LATENT_INDEX_NONE;
      --level;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      total = select_best<LATENT_LISTS_THREADS, k / LATENT_LISTS_THREADS>(
          k, columns(), k, [&](uint run) { return runs[run]; }, source, name, write, lane, sg, bins, shares);
    }
    split_release(arrivals + row, t);
  }
  for (uint at = total + t; at < k; at += LATENT_LISTS_THREADS) out[at] = LATENT_INDEX_NONE;
  write_window(indices, counts, lists.keys, row, position, live.keys, total, t, LATENT_LISTS_THREADS);
}

} // namespace latent_lists
