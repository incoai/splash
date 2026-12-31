#pragma once
#include <metal_stdlib>
using namespace metal;

// A radix select marks a row's `most` highest scores in a bitmap; of equal scores the earliest win. It reads only the
// bits below the sign, so that a -0 or a NaN stays inside the histogram.
constant constexpr uint kRadixBits = 12;
constant constexpr uint kRadixMostThreads = 1024;
// The largest multiple of 128 that keeps the scratch within a threadgroup's 32 KiB of memory.
constant constexpr uint kRadixCandidates = 1920;

// The exclusive prefix sum of the simdgroups' counts.
template <uint Threads>
inline uint radix_offset(threadgroup const uint *counts, uint lane, uint sg) {
  static_assert(Threads <= kRadixMostThreads && Threads % 32 == 0);
  const uint n = lane < Threads / 32 ? counts[lane] : 0u;
  return simd_shuffle(simd_prefix_exclusive_sum(n), ushort(sg));
}

// The bin that holds a pass's threshold.
struct RadixThreshold {
  uint bin;
  uint wanted; // how many of the bin's values are wanted
  uint all;    // whether those are all of them
  uint count;  // how many values the bin holds
};

// `candidates` are uint2(score, column) of the first pass's threshold bin.
struct RadixSelectScratch {
  atomic_uint histogram[1u << kRadixBits];
  uint2 candidates[kRadixCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kRadixMostThreads / 32];
  RadixThreshold threshold;
};
static_assert(sizeof(RadixSelectScratch) <= 32768, "a select's scratch fits a threadgroup's threadgroup memory");

// Leaves the threshold apart from the histogram, which the next pass clears. A `Scratch` needs no candidates.
template <uint Threads, uint Bits = kRadixBits, class Scratch>
inline void radix_threshold(threadgroup Scratch &x, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  constexpr uint kRun = (1u << Bits) < Threads ? 1u : (1u << Bits) / Threads;
  static_assert(kRun == 1 || (1u << Bits) % Threads == 0, "the threads share the bins out evenly");
  uint run[kRun];
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = below < bins ? atomic_load_explicit(&x.histogram[bins - 1 - below], memory_order_relaxed) : 0u;
    local += run[j];
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31) x.simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local + radix_offset<Threads>(x.simd_counts, lane, sg);
  if (above < wanted && above + local >= wanted)
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold = {bins - 1 - (tid * kRun + j), wanted - above, run[j] == wanted - above, run[j]};
        break;
      }
      above += run[j];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// A key is a score's bits or, with Ties, 0x7fffffff less the column, so that the earliest of equal scores wins. A pass
// takes Bits of them.
template <uint Threads, bool Ties, uint Bits = Threads >= 1024u ? 10u : 8u, typename Candidates, class Scratch>
inline void radix_candidate_passes(Candidates candidates, uint count, int high, uint equal, uint equal_mask,
                                   thread uint &prefix, thread uint &prefix_mask, thread uint &wanted, thread bool &all,
                                   threadgroup Scratch &x, uint tid, uint lane, uint sg) {
  for (; high >= 0 && !all; high -= int(Bits)) {
    const uint width = min(Bits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    for (uint b = tid; b < bins; b += Threads) atomic_store_explicit(&x.histogram[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += Threads) {
      const uint2 candidate = candidates[i];
      const uint key = Ties ? 0x7fffffffu - candidate.y : candidate.x;
      if ((candidate.x & equal_mask) == equal && (key & prefix_mask) == prefix)
        atomic_fetch_add_explicit(&x.histogram[(key >> shift) & (bins - 1)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    radix_threshold<Threads, Bits>(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0;
  }
}

// The row's other bits must have been written.
template <uint Threads, typename Candidates>
inline void radix_select_candidates(Candidates candidates, uint count, int high, uint prefix, uint prefix_mask,
                                    uint wanted, device uint *bits, threadgroup RadixSelectScratch &x, uint tid,
                                    uint lane, uint sg) {
  bool all = false;
  radix_candidate_passes<Threads, false>(candidates, count, high, 0u, 0u, prefix, prefix_mask, wanted, all, x, tid,
                                         lane, sg);
  uint earliest = 0, earliest_mask = 0;
  if (!all)
    radix_candidate_passes<Threads, true>(candidates, count, 30, prefix, prefix_mask, earliest, earliest_mask, wanted,
                                          all, x, tid, lane, sg);
  // After the bitmap's words, which the threadgroup may have written.
  threadgroup_barrier(mem_flags::mem_device);
  device atomic_uint *atomic_bits = reinterpret_cast<device atomic_uint *>(bits);
  for (uint i = tid; i < count; i += Threads) {
    const uint2 candidate = candidates[i];
    const uint v = candidate.x & prefix_mask;
    if (v > prefix || (v == prefix && ((0x7fffffffu - candidate.y) & earliest_mask) >= earliest))
      atomic_fetch_or_explicit(&atomic_bits[candidate.y / 32], 1u << (candidate.y % 32), memory_order_relaxed);
  }
}

inline uint radix_bits(device const float *scores, uint b) { return as_type<uint>(scores[b]); }
template <class Score> inline uint radix_bits(Score score, uint b) { return score(b); }

// The bits of mask word `w` that name one of the first `columns` columns.
inline uint radix_word_bits(uint columns, uint w) {
  const uint first = w * 32;
  return first >= columns ? 0u : (columns - first >= 32 ? ~0u : (1u << (columns - first)) - 1u);
}

// `s` holds the row's `columns` scores, or gives the bits of each. The column after them has none and is marked too.
template <uint Threads, class Scores>
inline void radix_select_row(Scores s, uint columns, uint words, device uint *bits, uint most,
                             threadgroup RadixSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kBins = 1u << kRadixBits;
  constexpr uint kSimdgroups = Threads / 32;
  if (columns <= most) {
    for (uint w = tid; w < words; w += Threads) bits[w] = radix_word_bits(columns + 1, w);
    return;
  }
  for (uint i = tid; i < kBins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Zero candidate_count after the entry barrier so callers that read it before entering cannot race with
  // tid == 0, while needing no extra barrier after radix_threshold.
  if (tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
  constexpr uint kShift0 = 31 - kRadixBits;
  for (uint b = tid; b < columns; b += Threads)
    atomic_fetch_add_explicit(&x.histogram[(radix_bits(s, b) >> kShift0) & (kBins - 1)], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  radix_threshold<Threads>(x, kBins, most, tid, lane, sg);
  const RadixThreshold threshold = x.threshold;
  const uint bin0 = threshold.bin;
  uint prefix = bin0 << kShift0;
  uint prefix_mask = (kBins - 1) << kShift0;
  uint wanted = threshold.wanted;
  bool all = threshold.all != 0;
  // The first bin fits: write the bitmap in one read, and gather that bin's scores for the later passes.
  if (all || threshold.count <= kRadixCandidates) {
    const uint per = (words + kSimdgroups - 1) / kSimdgroups;
    const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      const uint v = b < columns ? radix_bits(s, b) : 0u;
      const uint top = (v >> kShift0) & (kBins - 1);
      const bool take = b < columns && (all ? top >= bin0 : top > bin0);
      uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
      if (w == columns / 32) word |= 1u << (columns % 32);
      if (lane == 0) bits[w] = word;
      if (!all) {
        const bool eq = b < columns && top == bin0;
        const uint eq_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(eq)));
        if (eq_mask) {
          uint base = 0;
          if (lane == 0) base = atomic_fetch_add_explicit(&x.candidate_count, popcount(eq_mask), memory_order_relaxed);
          base = simd_broadcast_first(base);
          if (eq) x.candidates[base + popcount(eq_mask & ((1u << lane) - 1u))] = uint2(v, b);
        }
      }
    }
    if (all) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    radix_select_candidates<Threads>(x.candidates, atomic_load_explicit(&x.candidate_count, memory_order_relaxed),
                                     30 - int(kRadixBits), prefix, prefix_mask, wanted, bits, x, tid, lane, sg);
    return;
  }
  for (int high = 30 - int(kRadixBits); high >= 0 && !all; high -= int(kRadixBits)) {
    const uint width = min(kRadixBits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < bins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < columns; b += Threads) {
      const uint v = radix_bits(s, b);
      if ((v & prefix_mask) == prefix)
        atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    radix_threshold<Threads>(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0;
  }
  // Unless every score equal to the threshold is taken, count them first, so that the earliest are.
  const uint per = (words + kSimdgroups - 1) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint before = 0;
  if (!all) {
    uint equal = 0;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      equal += b < columns && (radix_bits(s, b) & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    before = radix_offset<Threads>(x.simd_counts, lane, sg);
  }
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < columns ? radix_bits(s, b) & prefix_mask : 0u;
    const bool equal = b < columns && v == prefix;
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    const bool take =
        (b < columns && v > prefix) || (equal && (all || before + popcount(equals & ((1u << lane) - 1u)) < wanted));
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (w == columns / 32) word |= 1u << (columns % 32);
    if (lane == 0) bits[w] = word;
    before += popcount(equals);
  }
}
