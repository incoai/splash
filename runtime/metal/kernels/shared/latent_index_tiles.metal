#include "metal/abi/LatentIndex.h"
#include "metal/abi/LatentIndexTiles.h"
#include "metal/kernels/common/latent_store.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>

using namespace metal;

// The indexer's scores and selection of latent_index.metal for a decode step's few rows (metal/abi/LatentIndexTiles.h),
// with the same bits.
//
// Scores. There a threadgroup of 256 threads scores a group a thread, each reading the row's 16 KB of queries from
// threadgroup memory and its key four values at a time, each load after the one before. Here a simdgroup scores eight
// columns, a candidate block whose keys lie in one page: its lanes hold the row's queries and the eight keys in
// registers, every load of them in flight at once, and multiply them as 8x8 matrices.
//
// A head's dot product sums in another order there than here. Both are exact, so they are the same bits: the indexer's
// queries and keys are rounded to a grid of one mantissa bit (LATENT_ROUND_FP4_POW2_SCALE), so a product is a multiple
// of the product of the vectors' lowest set bits, and 128 of them stay below 2^24 of it while the exponents of the two
// vectors span no more than kExactSpan together. The kernel checks that of every query and key, and sums a pair that
// does not pass in the paged scores' order. The sum over the heads rounds, and keeps that kernel's order and statement.

namespace latent_tiles {

constant constexpr uint kDim = LATENT_INDEX_DIM;
constant constexpr uint kHeads = LATENT_INDEX_MAX_HEADS;
constant constexpr uint kTile = LATENT_INDEX_TILE;
constant constexpr uint kSimdgroups = LATENT_INDEX_TILE_SIMDGROUPS;
constant constexpr uint kStep = 64;   // values of a vector eight MMAs multiply
constant constexpr uint kSteps = kDim / kStep;
constant constexpr uint kHeadBlocks = kHeads / 8;
static_assert(kSteps * kStep == kDim && kHeadBlocks == kSimdgroups, "simdgroup s checks head block s");

// With E the exponent of a vector's highest value and l that of its lowest set bit, a sum of 128 products of two
// vectors of one mantissa bit is below 2^(Eq + Ek + 9) and a multiple of 2^(lq + lk): exact in fp32 while Eq - lq + Ek
// - lk <= 15. A key's l is taken as its lowest value's exponent less one, a query's as it is.
constant constexpr uint kExactSpan = 14;
constant constexpr uint kNoSpan = 64;   // of a vector on no such grid, above every sum that passes
// The biased exponents the check admits, far from fp32's ends.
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

template <bool Kept>
inline void score_tiles(device const bfloat *q, device const float *weights, device const SplashKvPage *pages,
                        device const uint *positions, device float *scores, device const uint *counts,
                        device const uint *kept, constant LatentIndexParams &p, uint2 group, uint groups, uint lane,
                        uint sg, threadgroup float *row_weights, threadgroup float *dots, threadgroup uint *head_spans,
                        threadgroup uint *key_spans) {
  const uint row = group.x;
  if (row >= p.rows) return;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  // What waits for nothing: the row's limits, its weights, its queries (as matrix A, a lane two runs of a head of each
  // block) and, a lane a tile, the page of a tile's keys.
  const uint live = p.filter.limited ? counts[0] : 0xFFFFFFFFu;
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
  const uint tiles = (p.stride + kTile - 1) / kTile, simdgroups = groups * kSimdgroups;
  const uint passes = (tiles + simdgroups - 1) / simdgroups, first = (group.y * kSimdgroups + sg) * passes;
  const uint tile = first + lane;
  uint block = LATENT_INDEX_NONE;
  if (lane < passes && tile < tiles) {
    block = tile;
    if constexpr (Kept) block = kept[ulong(row) * p.filter.list_stride + tile];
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
  if (p.filter.limited && p.filter.first + row >= live) return;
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
  {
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
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

} // namespace latent_tiles

// A row's scores of p.stride columns, whole tiles, -inf past its groups. Grid (rows, threadgroups of a row's tiles).
// _kept takes the columns from the row's list of kept blocks of LATENT_INDEX_TILE groups.
#define LATENT_INDEX_TILES_ENTRY(Name, Kept)                                                                       \
  kernel void Name(device const bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],              \
                   device const SplashKvPage *pages [[buffer(2)]], device const uint *positions [[buffer(3)]],   \
                   device float *scores [[buffer(4)]], device const uint *counts [[buffer(5)]],                  \
                   device const uint *kept [[buffer(6)]], constant LatentIndexParams &p [[buffer(7)]],           \
                   uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],           \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {        \
    using namespace latent_tiles;                                                                                \
    threadgroup float row_weights[kSimdgroups * kHeads];                                                         \
    threadgroup float dots[kSimdgroups * kTile * kHeads];                                                        \
    threadgroup uint head_spans[kHeads], key_spans[kSimdgroups * kTile];                                         \
    score_tiles<Kept>(q, weights, pages, positions, scores, counts, kept, p, group, grid.y, lane, sg, row_weights, \
                      dots, head_spans, key_spans);                                                              \
  }
LATENT_INDEX_TILES_ENTRY(latent_index_scores_tiles, false)
LATENT_INDEX_TILES_ENTRY(latent_index_scores_tiles_kept, true)
#undef LATENT_INDEX_TILES_ENTRY

// Selection. There each pass reads the row again, a thread's scores one after another, for four passes of eight bits
// and two scans of three barriers for each 1,024 scores. Here a thread holds a run of consecutive scores in its
// registers, so that one scan orders the whole row, and the passes go down from the row's highest score in bins of ten
// bits: the first bins are 2^16 keys wide, 128 a power of two, which leave a few scores in the bin of the k-th.

namespace latent_tiles {

constant constexpr uint kSelectSimdgroups = LATENT_INDEX_SELECT_THREADS / 32;
constant constexpr uint kBinBits = 10;
constant constexpr uint kBins = 1u << kBinBits;
constant constexpr uint kFirstShift = 16;   // the first bins, 2^26 keys below the highest
constant constexpr uint kRestShift = 32 - kBinBits;   // the bins of every key below those
static_assert(kSelectSimdgroups == 32 && kBins == LATENT_INDEX_SELECT_THREADS,
              "a lane reads a simdgroup's share, and a thread a bin");
// The words of the simdgroups' shares: the live scores and the highest key, two passes' coarse bins and two scans'
// counts, each read behind one barrier before the next but one is written.
constant constexpr uint kShares = 6 * kSelectSimdgroups;

// The keys of four scores in the order of the scores (latent_index.metal latent_score_key), 0 for -inf and what is no
// number.
inline uint4 score_keys(uint4 bits) {
  const uint4 keys = bits ^ (as_type<uint4>(as_type<int4>(bits) >> 31) | 0x80000000u);
  return select(uint4(0), keys, keys - 0x00800000u <= uint4(0xFF000000u));
}

// The keys of columns [first, first + V) of a row's `count`, a multiple of four.
template <uint V> inline void load_keys(device const uint *line, uint first, uint count, thread uint4 (&keys)[V / 4]) {
  uint4 bits[V / 4];
#pragma unroll
  for (uint i = 0; i < V / 4; ++i) {
    const uint at = first + i * 4;
    bits[i] = at < count ? *reinterpret_cast<device const uint4 *>(line + at) : uint4(0xFF800000u);
  }
#pragma unroll
  for (uint i = 0; i < V / 4; ++i) keys[i] = score_keys(bits[i]);
}

// The exclusive prefix sum of each thread's `value` in simdgroup and lane order, and the total in `total`.
inline uint scan_shares(uint value, threadgroup uint *shares, uint lane, uint sg, thread uint &total) {
  const uint before = simd_prefix_exclusive_sum(value);
  if (lane == 31) shares[sg] = before + value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint share = shares[lane];
  total = simd_sum(share);
  return before + simd_sum(lane < sg ? share : 0u);
}

// Held: V scores a thread hold the row, which stays in the registers.
template <uint V, bool Held>
inline void select_row(device const uint *scores, device uint *selected, device const uint *counts,
                       device const uint *kept, constant LatentSelectParams &p, uint row, uint lane, uint sg,
                       threadgroup atomic_uint *histograms, threadgroup uint *shares) {
  if (row >= p.rows) return;
  const uint t = sg * 32 + lane;
  device const uint *line = scores + ulong(row) * p.stride;
  device uint *out = selected + ulong(row) * p.out_stride;
  const uint live_rows = p.filter.limited ? counts[0] : 0xFFFFFFFFu;
  constexpr uint Row = LATENT_INDEX_SELECT_THREADS * V;
  const uint rounds = Held ? 1 : (p.count + Row - 1) / Row;
  uint4 keys[V / 4];
  if (Held) load_keys<V>(line, t * V, p.count, keys);
  if (p.filter.limited && p.filter.first + row >= live_rows) {
    for (uint i = t; i < p.k; i += LATENT_INDEX_SELECT_THREADS) out[i] = LATENT_INDEX_NONE;
    return;
  }
  atomic_store_explicit(&histograms[t], 0u, memory_order_relaxed);
  uint live = 0, top = 0;
  for (uint round = 0; round < rounds; ++round) {
    if (!Held) load_keys<V>(line, round * Row + t * V, p.count, keys);
#pragma unroll
    for (uint i = 0; i < V / 4; ++i) {
      const uint4 some = select(uint4(0), uint4(1), keys[i] != uint4(0));
      live += some.x + some.y + some.z + some.w;
      top = max(top, max(max(keys[i].x, keys[i].y), max(keys[i].z, keys[i].w)));
    }
  }
  live = simd_sum(live);
  top = simd_max(top);
  if (lane == 0) {
    shares[sg] = live;
    shares[kSelectSimdgroups + sg] = top;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total = simd_sum(shares[lane]), highest = simd_max(shares[kSelectSimdgroups + lane]);
  const bool all = total <= p.k;
  // The keys at least `base` below the highest and less than base + 2^shift hold the k-th highest: every one above them
  // is among the top k, and of them the first `remaining` by index, all of them unless `ranked`.
  uint base = 0, shift = 0, remaining = p.k;
  bool ranked = false;
  if (!all) {
    uint bins = kBins;
    shift = kFirstShift;
    for (uint pass = 0;; ++pass) {
      threadgroup atomic_uint *now = histograms + (pass & 1) * kBins, *next = histograms + (~pass & 1) * kBins;
      threadgroup uint *coarse = shares + (2 + (pass & 1)) * kSelectSimdgroups;
      for (uint round = 0; round < rounds; ++round) {
        if (!Held) load_keys<V>(line, round * Row + t * V, p.count, keys);
#pragma unroll
        for (uint i = 0; i < V / 4; ++i) {
          const uint4 below = highest - keys[i], bin = (below - base) >> shift;
#pragma unroll
          for (uint c = 0; c < 4; ++c)
            if (keys[i][c] && below[c] >= base && bin[c] < bins)
              atomic_fetch_add_explicit(&now[bin[c]], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint mine = simd_sum(atomic_load_explicit(&now[t], memory_order_relaxed));
      if (lane == 0) coarse[sg] = mine;
      atomic_store_explicit(&next[t], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Every simdgroup finds the k-th's 32 bins, then its bin.
      const uint share = coarse[lane], before = simd_prefix_exclusive_sum(share);
      const bool here = before < remaining && remaining - before <= share;
      if (!simd_any(here)) {
        // Below the first bins, which the bins of all the rest follow.
        remaining -= simd_sum(share);
        base += kBins << shift;
        shift = kRestShift;
        continue;
      }
      const uint chunk = simd_sum(here ? lane : 0u), above = simd_sum(here ? before : 0u);
      const uint fine = atomic_load_explicit(&now[chunk * 32 + lane], memory_order_relaxed);
      const uint until = above + simd_prefix_exclusive_sum(fine);
      const bool found = until < remaining && remaining - until <= fine;
      base += (chunk * 32 + simd_sum(found ? lane : 0u)) << shift;
      remaining -= simd_sum(found ? until : 0u);
      ranked = simd_sum(found ? fine : 0u) != remaining;
      if (!ranked || !shift) break;
      const uint bits = min(shift, kBinBits);
      bins = 1u << bits;
      shift -= bits;
    }
  }
  // In index order: the keys above, and the first `remaining` of those equal.
  uint ties = 0, written = 0;
  for (uint round = 0; round < rounds; ++round) {
    if (!Held) load_keys<V>(line, round * Row + t * V, p.count, keys);
    uint take = 0, equal = 0;
#pragma unroll
    for (uint i = 0; i < V / 4; ++i) {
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
      uint rank = ties + scan_shares(popcount(equal), shares + 4 * kSelectSimdgroups, lane, sg, tied);
      ties += tied;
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
    uint at = written + scan_shares(popcount(take), shares + 5 * kSelectSimdgroups, lane, sg, taken);
    written += taken;
    const uint first = round * Row + t * V;
#pragma unroll
    for (uint b = 0; b < V / LATENT_INDEX_TILE; ++b) {
      const uint column = first + b * LATENT_INDEX_TILE;
      uint ids = (take >> (b * LATENT_INDEX_TILE)) & 0xFFu;
      if (!ids) continue;
      uint group = column;
      if (p.filter.block) group =
          kept[ulong(row) * p.filter.list_stride + column / LATENT_INDEX_TILE] * LATENT_INDEX_TILE;
#pragma unroll
      for (uint i = 0; i < LATENT_INDEX_TILE; ++i)
        if ((ids >> i) & 1) {
          if (at < p.k) out[at] = group + i;
          ++at;
        }
    }
    // The next round writes the shares the last scan read.
    if (!Held) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint at = min(written, p.k) + t; at < p.k; at += LATENT_INDEX_SELECT_THREADS) out[at] = LATENT_INDEX_NONE;
}

} // namespace latent_tiles

// Each row's top p.k of its first p.count scores as latent_index_select takes them. p.count and p.stride are whole
// tiles and a filter's blocks one tile. A threadgroup a row. _held_N: N scores a thread, at most N * 1,024 of them.
#define LATENT_INDEX_TILES_SELECT(Name, V, Held)                                                                \
  [[max_total_threads_per_threadgroup(LATENT_INDEX_SELECT_THREADS)]] kernel void Name(                          \
      device const uint *scores [[buffer(0)]], device uint *selected [[buffer(1)]],                             \
      device const uint *counts [[buffer(2)]], device const uint *kept [[buffer(3)]],                           \
      constant LatentSelectParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],                  \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                    \
    using namespace latent_tiles;                                                                               \
    threadgroup atomic_uint histograms[2 * kBins];                                                              \
    threadgroup uint shares[kShares];                                                                           \
    select_row<V, Held>(scores, selected, counts, kept, p, row, lane, sg, histograms, shares);                  \
  }
LATENT_INDEX_TILES_SELECT(latent_index_select_held_8, LATENT_INDEX_SELECT_FEW, true)
LATENT_INDEX_TILES_SELECT(latent_index_select_held_16, LATENT_INDEX_SELECT_MORE, true)
LATENT_INDEX_TILES_SELECT(latent_index_select_rounds, LATENT_INDEX_SELECT_MANY, false)
#undef LATENT_INDEX_TILES_SELECT
