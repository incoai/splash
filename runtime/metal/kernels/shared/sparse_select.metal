#include "metal/abi/SparseSelect.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/sparse_select.h"

namespace {

constant constexpr uint SPARSE_ZERO_KEY = 0x80000000u;
constant constexpr uint kZeroBin = SPARSE_ZERO_KEY >> 21;
constant constexpr uint kLowBins = 1u << 10;

struct SparseSelectHeader {
  uint prefix;      // Matched prefix bits, or the full key for an exact cutoff.
  uint mask;        // Bitmask of the matched prefix.
  uint wanted;      // Needed elements from the threshold bin.
  uint bin_count;   // Total elements in the threshold bin.
  uint above_total; // Total elements strictly above the threshold bin.
  uint refined;     // 0 = 11-bit prefix, 1 = 22-bit refined prefix.
  uint pad0;
  uint pad1;
  // Offset 32: atomic cursors for lock-free gather.
  uint gt_cursor;
  uint cand_cursor;
};

inline device uchar *sparse_row_scratch_by(device uchar *scratch, uint row_scratch_bytes, uint row) {
  return scratch + ulong(row) * row_scratch_bytes;
}

inline device SparseSelectHeader *sparse_row_header(device uchar *row_scratch) {
  return reinterpret_cast<device SparseSelectHeader *>(row_scratch);
}

inline device atomic_uint *sparse_row_gt_cursor(device uchar *row_scratch) {
  return reinterpret_cast<device atomic_uint *>(row_scratch + 32);
}

inline device atomic_uint *sparse_row_cand_cursor(device uchar *row_scratch) {
  return reinterpret_cast<device atomic_uint *>(row_scratch + 36);
}

inline device uint *sparse_row_hists(device uchar *row_scratch) {
  return reinterpret_cast<device uint *>(row_scratch + SPARSE_SELECT_HEADER_BYTES);
}

inline device uint2 *sparse_row_cands_by(device uchar *row_scratch, uint shards) {
  return reinterpret_cast<device uint2 *>(row_scratch + SPARSE_SELECT_HEADER_BYTES +
                                          ulong(shards) * SPARSE_SELECT_BINS * sizeof(uint));
}

inline device uint *sparse_row_words(device uchar *row_scratch, uint shards) {
  return reinterpret_cast<device uint *>(sparse_row_cands_by(row_scratch, shards));
}

// Warp-accelerated in-threadgroup bitonic sort of up to SPARSE_KEYS (2048) uint32
// indices: stages j < 32 execute completely in registers via simd_shuffle_xor,
// cutting threadgroup barriers for N=2048 from 66 down to 28.
inline void bitonic_sort_2048(threadgroup uint *buf, uint n_pow2, uint tid, uint lane, uint sg) {
  if (n_pow2 < 32u) {
    for (uint k = 2u; k <= n_pow2; k <<= 1) {
      for (uint j = k >> 1; j > 0u; j >>= 1) {
        for (uint idx = tid; idx < (n_pow2 >> 1); idx += SPARSE_SELECT_THREADS) {
          const uint lo = idx & (j - 1u);
          const uint i = ((idx - lo) << 1) + lo;
          const uint partner = i ^ j;
          const bool ascending = (i & k) == 0u;
          const uint a = buf[i];
          const uint b = buf[partner];
          if ((a > b) == ascending) {
            buf[i] = b;
            buf[partner] = a;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }
  const uint blocks = n_pow2 >> 5; // 32 elements per warp block
  // Sort each 32-element block in registers (k = 2, 4, 8, 16, 32 -> 0 barriers).
  for (uint b = sg; b < blocks; b += (SPARSE_SELECT_THREADS >> 5)) {
    const uint i = b * 32u + lane;
    uint val = buf[i];
    for (uint k = 2u; k <= 32u; k <<= 1) {
      const bool ascending = (i & k) == 0u;
      for (uint j = k >> 1; j > 0u; j >>= 1) {
        const uint pval = simd_shuffle_xor(val, j);
        const bool is_lo = (lane & j) == 0u;
        val = (is_lo == ascending) ? min(val, pval) : max(val, pval);
      }
    }
    buf[i] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Outer bitonic merge stages k = 64..n_pow2.
  for (uint k = 64u; k <= n_pow2; k <<= 1) {
    for (uint j = k >> 1; j >= 32u; j >>= 1) {
      for (uint idx = tid; idx < (n_pow2 >> 1); idx += SPARSE_SELECT_THREADS) {
        const uint lo = idx & (j - 1u);
        const uint i = ((idx - lo) << 1) + lo;
        const uint partner = i ^ j;
        const bool ascending = (i & k) == 0u;
        const uint a = buf[i];
        const uint b = buf[partner];
        if ((a > b) == ascending) {
          buf[i] = b;
          buf[partner] = a;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Bottom 5 stages j = 16, 8, 4, 2, 1 in registers per 32-element block.
    for (uint b = sg; b < blocks; b += (SPARSE_SELECT_THREADS >> 5)) {
      const uint i = b * 32u + lane;
      const bool ascending = (i & k) == 0u;
      uint val = buf[i];
#pragma unroll
      for (uint j = 16u; j > 0u; j >>= 1) {
        const uint pval = simd_shuffle_xor(val, j);
        const bool is_lo = (lane & j) == 0u;
        val = (is_lo == ascending) ? min(val, pval) : max(val, pval);
      }
      buf[i] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline void sparse_select_hist_core(device const float *scores, device uchar *scratch, uint score_stride, uint shards,
                                    uint row_scratch_bytes, uint length, uint shard, uint row, uint tid, uint lane,
                                    threadgroup atomic_uint (&hist)[2][SPARSE_SELECT_BINS]) {
  const uint chunk = ((length + shards - 1u) / shards + 3u) & ~3u;
  const uint start = min(shard * chunk, length);
  const uint end = min(start + chunk, length);
  for (uint i = tid; i < 2 * SPARSE_SELECT_BINS; i += SPARSE_SELECT_THREADS)
    atomic_store_explicit(&hist[i / SPARSE_SELECT_BINS][i % SPARSE_SELECT_BINS], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float *s = scores + ulong(row) * score_stride;
  const uint replica = tid & 1u;
  uint zeros = 0;
  const auto count_score = [&](float score) __attribute__((always_inline)) {
    const uint key = sparse_score_key(score);
    if (key == SPARSE_ZERO_KEY) {
      ++zeros;
    } else {
      const uint bin = key >> 21;
      // Lane 0 adds exact zeros to replica 0. Keep positive subnormals
      // sharing that bin in replica 1, without another reduction or barrier.
      const uint copy = bin == kZeroBin ? 1u : replica;
      atomic_fetch_add_explicit(&hist[copy][bin], 1u, memory_order_relaxed);
    }
  };
  if (start < end) {
    const uint count = end - start;
    if ((reinterpret_cast<ulong>(s + start) & 15u) == 0u) {
      const uint quads = count / 4;
      device const float4 *s4 = reinterpret_cast<device const float4 *>(s + start);
      for (uint q = tid; q < quads; q += SPARSE_SELECT_THREADS) {
        const float4 vals = s4[q];
#pragma unroll
        for (uint c = 0; c < 4; ++c) count_score(vals[c]);
      }
      const uint tail = start + quads * 4 + tid;
      if (tail < end) count_score(s[tail]);
    } else {
      for (uint i = start + tid; i < end; i += SPARSE_SELECT_THREADS) count_score(s[i]);
    }
  }
  zeros = simd_sum(zeros);
  if (!lane && zeros) atomic_fetch_add_explicit(&hist[0][kZeroBin], zeros, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uchar *row_scratch = sparse_row_scratch_by(scratch, row_scratch_bytes, row);
  device uint *out_hist = sparse_row_hists(row_scratch) + ulong(shard) * SPARSE_SELECT_BINS;
  for (uint bin = tid; bin < SPARSE_SELECT_BINS; bin += SPARSE_SELECT_THREADS) {
    const uint first = atomic_load_explicit(&hist[0][bin], memory_order_relaxed);
    out_hist[bin] = first + atomic_load_explicit(&hist[1][bin], memory_order_relaxed);
    if (bin == kZeroBin) sparse_row_words(row_scratch, shards)[shard] = first;
  }
}

struct SparseCutoffBin {
  uint index, above, count;
};

// Exactly one thread owns the bin containing the requested rank.
// Re-read counts only on that winning thread after the barrier so no
// thread-local array stays live across threadgroup_barrier under macOS 27
// shader validation.
template <uint Bins, typename Count>
__attribute__((always_inline)) inline SparseCutoffBin sparse_cutoff_bin(uint needed, uint tid, uint lane, uint sg,
                                                                        threadgroup uint (&sg_sums)[8], Count count) {
  constexpr uint kRun = Bins / SPARSE_SELECT_THREADS;
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    local += count(Bins - 1 - (tid * kRun + j));
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31) sg_sums[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local;
  for (uint g = 0; g < sg; ++g) above += sg_sums[g];
  if (above < needed && above + local >= needed) {
    for (uint j = 0; j < kRun; ++j) {
      const uint c = count(Bins - 1 - (tid * kRun + j));
      if (above + c >= needed) return {Bins - 1 - (tid * kRun + j), above, c};
      above += c;
    }
  }
  return {};
}

inline SparseCutoffBin sparse_sharded_bin(device uchar *row_scratch, uint shards, uint needed, uint tid, uint lane,
                                          uint sg, threadgroup uint (&sg_sums)[8]) {
  device const uint *hists = sparse_row_hists(row_scratch);
  return sparse_cutoff_bin<SPARSE_SELECT_BINS>(needed, tid, lane, sg, sg_sums,
                                               [hists, shards](uint bin) __attribute__((always_inline)) {
                                                 uint sum = 0;
                                                 for (uint s = 0; s < shards; ++s)
                                                   sum += hists[ulong(s) * SPARSE_SELECT_BINS + bin];
                                                 return sum;
                                               });
}

inline void sparse_select_thresh_core(device uchar *scratch, uint top_k, uint shards, uint row_scratch_bytes, uint row,
                                      uint tid, uint lane, uint sg, threadgroup uint (&sg_sums)[8]) {
  device uchar *row_scratch = sparse_row_scratch_by(scratch, row_scratch_bytes, row);
  auto bin = sparse_sharded_bin(row_scratch, shards, top_k, tid, lane, sg, sg_sums);
  if (bin.count) {
    device SparseSelectHeader *hdr = sparse_row_header(row_scratch);
    bool exact = false;
    if (bin.index == kZeroBin) {
      device const uint *counts = sparse_row_words(row_scratch, shards);
      uint zeros = 0;
      for (uint s = 0; s < shards; ++s) zeros += counts[s];
      // Everything else in bin 1024 is strictly positive. If those alone
      // fill the rank we still need to refine, even if there are many zeros.
      const uint positive = bin.above + bin.count - zeros;
      if (positive < top_k) {
        bin.above = positive;
        bin.count = zeros;
        exact = true;
      }
    }
    hdr->prefix = bin.index << 21;
    hdr->mask = exact ? ~0u : 0xffe00000u;
    hdr->wanted = top_k - bin.above;
    hdr->bin_count = bin.count;
    hdr->above_total = bin.above;
    hdr->refined = 0u;
  }
  if (!tid) {
    atomic_store_explicit(sparse_row_gt_cursor(row_scratch), 0u, memory_order_relaxed);
    atomic_store_explicit(sparse_row_cand_cursor(row_scratch), 0u, memory_order_relaxed);
  }
}

inline bool sparse_needs_refinement(device const SparseSelectHeader *hdr) {
  return hdr->mask != ~0u && hdr->wanted != hdr->bin_count &&
         hdr->bin_count > SPARSE_SELECT_MAX_CANDS;
}

inline void sparse_select_refine_hist_core(device const float *scores, device uchar *scratch, uint score_stride,
                                           uint shards, uint row_scratch_bytes, uint length, uint shard, uint row,
                                           uint tid, threadgroup atomic_uint (&hist)[2][SPARSE_SELECT_BINS]) {
  device uchar *row_scratch = sparse_row_scratch_by(scratch, row_scratch_bytes, row);
  device const SparseSelectHeader *hdr = sparse_row_header(row_scratch);
  if (!sparse_needs_refinement(hdr)) return;

  const uint prefix1 = hdr->prefix;
  for (uint i = tid; i < 2 * SPARSE_SELECT_BINS; i += SPARSE_SELECT_THREADS)
    atomic_store_explicit(&hist[i / SPARSE_SELECT_BINS][i % SPARSE_SELECT_BINS], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint chunk = ((length + shards - 1u) / shards + 3u) & ~3u;
  const uint start = min(shard * chunk, length);
  const uint end = min(start + chunk, length);
  device const float *s = scores + ulong(row) * score_stride;
  const uint replica = tid & 1u;
  if (start < end) {
    const uint count = end - start;
    if ((reinterpret_cast<ulong>(s + start) & 15u) == 0u) {
      const uint quads = count / 4;
      device const float4 *s4 = reinterpret_cast<device const float4 *>(s + start);
      for (uint q = tid; q < quads; q += SPARSE_SELECT_THREADS) {
        const float4 vals = s4[q];
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
          const uint key = sparse_score_key(vals[c]);
          if ((key & 0xffe00000u) == prefix1)
            atomic_fetch_add_explicit(&hist[replica][(key >> 10) & (SPARSE_SELECT_BINS - 1)], 1u,
                                      memory_order_relaxed);
        }
      }
      const uint tail = start + quads * 4 + tid;
      if (tail < end) {
        const uint key = sparse_score_key(s[tail]);
        if ((key & 0xffe00000u) == prefix1)
          atomic_fetch_add_explicit(&hist[replica][(key >> 10) & (SPARSE_SELECT_BINS - 1)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint i = start + tid; i < end; i += SPARSE_SELECT_THREADS) {
        const uint key = sparse_score_key(s[i]);
        if ((key & 0xffe00000u) == prefix1)
          atomic_fetch_add_explicit(&hist[replica][(key >> 10) & (SPARSE_SELECT_BINS - 1)], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uint *out_hist = sparse_row_hists(row_scratch) + ulong(shard) * SPARSE_SELECT_BINS;
  for (uint bin = tid; bin < SPARSE_SELECT_BINS; bin += SPARSE_SELECT_THREADS) {
    out_hist[bin] = atomic_load_explicit(&hist[0][bin], memory_order_relaxed) +
                    atomic_load_explicit(&hist[1][bin], memory_order_relaxed);
  }
}

inline void sparse_select_refine_thresh_core(device uchar *scratch, device const float *scores, uint score_stride,
                                             uint length, uint shards, uint row_scratch_bytes, uint row, uint tid,
                                             uint lane, uint sg, threadgroup uint (&sg_sums)[8],
                                             threadgroup atomic_uint (&low_hist)[kLowBins]) {
  device uchar *row_scratch = sparse_row_scratch_by(scratch, row_scratch_bytes, row);
  device SparseSelectHeader *hdr = sparse_row_header(row_scratch);
  if (!sparse_needs_refinement(hdr)) return;

  const uint needed = hdr->wanted, prev_above = hdr->above_total, prev_prefix = hdr->prefix;
  const auto bin = sparse_sharded_bin(row_scratch, shards, needed, tid, lane, sg, sg_sums);
  if (bin.count) {
    hdr->prefix = prev_prefix | (bin.index << 10);
    hdr->mask = 0xfffffc00u;
    hdr->wanted = needed - bin.above;
    hdr->bin_count = bin.count;
    hdr->above_total = prev_above + bin.above;
    hdr->refined = 1u;
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (!sparse_needs_refinement(hdr)) return;

  // An oversized 22-bit bin needs just one more digit, not another full selection.
  const uint prefix = hdr->prefix, remaining = hdr->wanted, above = hdr->above_total;
  for (uint i = tid; i < kLowBins; i += SPARSE_SELECT_THREADS)
    atomic_store_explicit(&low_hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float *s = scores + ulong(row) * score_stride;
  for (uint i = tid; i < length; i += SPARSE_SELECT_THREADS) {
    const uint key = sparse_score_key(s[i]);
    if ((key & 0xfffffc00u) != prefix) continue;
    const uint digit = key & (kLowBins - 1u);
    if (simd_all(digit == simd_broadcast_first(digit))) {
      const uint count = simd_sum(1u);
      if (simd_is_first()) atomic_fetch_add_explicit(&low_hist[digit], count, memory_order_relaxed);
    } else {
      atomic_fetch_add_explicit(&low_hist[digit], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto low = sparse_cutoff_bin<kLowBins>(remaining, tid, lane, sg, sg_sums,
                                               [&](uint digit) __attribute__((always_inline)) {
                                                 return atomic_load_explicit(&low_hist[digit], memory_order_relaxed);
                                               });
  if (low.count) {
    hdr->prefix = prefix | low.index;
    hdr->mask = ~0u;
    hdr->wanted = remaining - low.above;
    hdr->bin_count = low.count;
    hdr->above_total = above + low.above;
  }
}

inline void sparse_select_gather_core(device const float *scores, device uint *positions, device uchar *scratch,
                                      uint score_stride, uint top_k, uint shards, uint row_scratch_bytes, uint length,
                                      uint dst_row, uint shard, uint row, uint tid, uint lane) {
  device uchar *row_scratch = sparse_row_scratch_by(scratch, row_scratch_bytes, row);
  device const SparseSelectHeader *hdr = sparse_row_header(row_scratch);
  const uint prefix = hdr->prefix, mask = hdr->mask, wanted = hdr->wanted, bin_count = hdr->bin_count;
  const bool take_all = wanted == bin_count;
  const bool exact = mask == ~0u && !take_all;

  device uint *out = positions + ulong(dst_row) * top_k;
  device uint2 *cands = sparse_row_cands_by(row_scratch, shards);
  device atomic_uint *gt_cursor = sparse_row_gt_cursor(row_scratch);
  device atomic_uint *cand_cursor = sparse_row_cand_cursor(row_scratch);

  const uint chunk = ((length + shards - 1u) / shards + 3u) & ~3u;
  const uint start = min(shard * chunk, length);
  const uint end = min(start + chunk, length);
  device const float *s = scores + ulong(row) * score_stride;

  auto emit = [mask, prefix, take_all, exact, lane, gt_cursor, cand_cursor, out, cands, row_scratch,
               shards](uint idx, uint key, bool valid) __attribute__((always_inline)) {
    const uint km = key & mask;
    const bool is_gt = valid && (take_all ? (km >= prefix) : (km > prefix));
    const bool is_eq = valid && !take_all && (km == prefix);
    const uint gt_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
    if (gt_mask) {
      uint base = 0;
      if (!lane) base = atomic_fetch_add_explicit(gt_cursor, popcount(gt_mask), memory_order_relaxed);
      base = simd_broadcast_first(base);
      if (is_gt) out[base + popcount(gt_mask & ((1u << lane) - 1u))] = idx;
    }
    const uint eq_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    if (exact) {
      if (!lane) sparse_row_words(row_scratch, shards)[idx / 32] = eq_mask;
    } else if (eq_mask) {
      uint base = 0;
      if (!lane) base = atomic_fetch_add_explicit(cand_cursor, popcount(eq_mask), memory_order_relaxed);
      base = simd_broadcast_first(base);
      if (is_eq) {
        const uint pos = base + popcount(eq_mask & ((1u << lane) - 1u));
        if (pos < SPARSE_SELECT_MAX_CANDS) cands[pos] = uint2(key, idx);
      }
    }
  };

  if (exact) {
    // Give each SIMD group complete bitmap words, including the partial last
    // word. One pass both compacts greater keys and records every tied index.
    for (uint base = shard * SPARSE_SELECT_THREADS; base < length; base += shards * SPARSE_SELECT_THREADS) {
      const uint idx = base + tid;
      if (idx - lane < length) emit(idx, idx < length ? sparse_score_key(s[idx]) : 0u, idx < length);
    }
  } else if (start < end) {
    const uint count = end - start;
    if ((reinterpret_cast<ulong>(s + start) & 15u) == 0u) {
      const uint quads = count / 4;
      device const float4 *s4 = reinterpret_cast<device const float4 *>(s + start);
      const uint full_iters = (quads + SPARSE_SELECT_THREADS - 1) / SPARSE_SELECT_THREADS;
      for (uint it = 0; it < full_iters; ++it) {
        const uint q = it * SPARSE_SELECT_THREADS + tid;
        const bool valid = q < quads;
        const float4 vals = valid ? s4[q] : float4(0.0f);
#pragma unroll
        for (uint c = 0; c < 4; ++c)
          emit(start + q * 4 + c, valid ? sparse_score_key(vals[c]) : 0u, valid);
      }
      const uint tail = start + quads * 4 + tid;
      const bool valid = tail < end;
      emit(tail, valid ? sparse_score_key(s[tail]) : 0u, valid);
    } else {
      const uint full_iters = (count + SPARSE_SELECT_THREADS - 1) / SPARSE_SELECT_THREADS;
      for (uint it = 0; it < full_iters; ++it) {
        const uint idx = start + it * SPARSE_SELECT_THREADS + tid;
        const bool valid = idx < end;
        emit(idx, valid ? sparse_score_key(s[idx]) : 0u, valid);
      }
    }
  }
}

inline void sparse_select_finalize_core(device uint *positions, device uchar *scratch,
                                        uint top_k, uint shards, uint row_scratch_bytes,
                                        uint length, uint dst_row, uint row, uint tid, uint lane, uint sg,
                                        threadgroup SparseSelectScratch &tg, threadgroup uint (&sort_buf)[SPARSE_KEYS]) {
  device uchar *row_scratch = sparse_row_scratch_by(scratch, row_scratch_bytes, row);
  device const SparseSelectHeader *hdr = sparse_row_header(row_scratch);
  const uint wanted = hdr->wanted, bin_count = hdr->bin_count, above_total = hdr->above_total;
  const bool take_all = wanted == bin_count;
  device uint *out = positions + ulong(dst_row) * top_k;

  if (hdr->mask == ~0u && !take_all) {
    // Visit the bitmap in cache order. Stop as soon as we have the oldest
    // `wanted` ties. The greater keys already occupy out[0..above_total).
    device const uint *bitmap = sparse_row_words(row_scratch, shards);
    const uint words = (length + 31u) / 32u;
    uint remaining = wanted;
    for (uint base = 0; base < words && remaining; base += SPARSE_SELECT_THREADS) {
      const uint word = base + tid;
      uint bits = word < words ? bitmap[word] : 0u;
      const uint count = popcount(bits);
      const uint before = sparse_prefix(count, tg, lane, sg);
      uint dst = top_k - remaining + before;
      while (bits && dst < top_k) {
        out[dst++] = word * 32u + ctz(bits);
        bits &= bits - 1u;
      }
      if (tid == SPARSE_SELECT_THREADS - 1u) tg.count = before + count;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      remaining -= min(remaining, tg.count);
    }
    if (!above_total) return;
    threadgroup_barrier(mem_flags::mem_device);
  } else if (!take_all) {
    device const uint2 *cands = sparse_row_cands_by(row_scratch, shards);
    uint threshold = hdr->prefix, mask = hdr->mask, rem = wanted;
    bool all = false;
    if (hdr->refined) {
      constexpr int shifts[2] = {5, 0};
      for (uint pass = 0; pass < 2 && !all; ++pass) {
        const int shift = shifts[pass];
        constexpr uint nbins = 32u;
        atomic_store_explicit(&tg.bins[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < bin_count; i += SPARSE_SELECT_THREADS) {
          const uint key = cands[i].x;
          if ((key & mask) == threshold)
            atomic_fetch_add_explicit(&tg.bins[(key >> shift) & (nbins - 1u)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = tid < nbins ? atomic_load_explicit(&tg.bins[nbins - 1 - tid], memory_order_relaxed) : 0u;
        const uint above = sparse_prefix(count, tg, lane, sg);
        if (tid < nbins && above < rem && above + count >= rem) {
          tg.digit = nbins - 1 - tid;
          tg.remaining = rem - above;
          tg.count = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threshold |= tg.digit << shift;
        mask |= (nbins - 1u) << shift;
        rem = tg.remaining;
        all = (rem == tg.count);
      }
    } else {
      constexpr int shifts[3] = {13, 5, 0};
      constexpr uint widths[3] = {8, 8, 5};
      for (uint pass = 0; pass < 3 && !all; ++pass) {
        const int shift = shifts[pass];
        const uint nbins = 1u << widths[pass];
        const uint bmask = nbins - 1u;
        atomic_store_explicit(&tg.bins[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < bin_count; i += SPARSE_SELECT_THREADS) {
          const uint key = cands[i].x;
          if ((key & mask) == threshold)
            atomic_fetch_add_explicit(&tg.bins[(key >> shift) & bmask], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = tid < nbins ? atomic_load_explicit(&tg.bins[nbins - 1 - tid], memory_order_relaxed) : 0u;
        const uint above = sparse_prefix(count, tg, lane, sg);
        if (tid < nbins && above < rem && above + count >= rem) {
          tg.digit = nbins - 1 - tid;
          tg.remaining = rem - above;
          tg.count = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threshold |= tg.digit << shift;
        mask |= bmask << shift;
        rem = tg.remaining;
        all = (rem == tg.count);
      }
    }

    uint tie_prefix = 0u, tie_mask = 0u;
    if (!all) {
      uint tie_rem = rem;
      bool tie_all = false;
      for (int shift = 24; shift >= 0 && !tie_all; shift -= 8) {
        atomic_store_explicit(&tg.bins[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < bin_count; i += SPARSE_SELECT_THREADS) {
          const uint2 entry = cands[i];
          if ((entry.x & mask) == threshold) {
            const uint inv_idx = ~entry.y;
            if ((inv_idx & tie_mask) == tie_prefix)
              atomic_fetch_add_explicit(&tg.bins[(inv_idx >> shift) & 255u], 1u, memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = atomic_load_explicit(&tg.bins[255 - tid], memory_order_relaxed);
        const uint above = sparse_prefix(count, tg, lane, sg);
        if (above < tie_rem && above + count >= tie_rem) {
          tg.digit = 255 - tid;
          tg.remaining = tie_rem - above;
          tg.count = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_prefix |= tg.digit << shift;
        tie_mask |= 255u << shift;
        tie_rem = tg.remaining;
        tie_all = (tie_rem == tg.count);
      }
    }

    if (!tid) atomic_store_explicit(&tg.bins[0], above_total, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < bin_count; i += SPARSE_SELECT_THREADS) {
      const uint2 entry = cands[i];
      const uint km = entry.x & mask;
      const bool take = (km > threshold) || (km == threshold && (all || ((~entry.y) & tie_mask) >= tie_prefix));
      if (take) {
        const uint pos = atomic_fetch_add_explicit(&tg.bins[0], 1u, memory_order_relaxed);
        if (pos < top_k) out[pos] = entry.y;
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  uint n_pow2 = 1u;
  while (n_pow2 < top_k) n_pow2 <<= 1;
  for (uint i = tid; i < n_pow2; i += SPARSE_SELECT_THREADS) sort_buf[i] = i < top_k ? out[i] : UINT_MAX;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bitonic_sort_2048(sort_buf, n_pow2, tid, lane, sg);
  for (uint i = tid; i < top_k; i += SPARSE_SELECT_THREADS) out[i] = sort_buf[i];
}

} // namespace

kernel void sparse_select_hist_indirect(device const float *scores [[buffer(0)]],
                                        device uchar *scratch [[buffer(1)]],
                                        device const uint *fallback_rows [[buffer(2)]],
                                        device const SparseLiteFallbackWave *wave [[buffer(3)]],
                                        constant SparseLiteParams &p [[buffer(4)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  const uint wave_rows = wave->wave_rows;
  if (group.y >= wave_rows || group.x >= wave->shards) return;
  const uint dst_row = fallback_rows[wave->wave_base + group.y];
  threadgroup atomic_uint hist[2][SPARSE_SELECT_BINS];
  sparse_select_hist_core(scores, scratch, p.score_stride, wave->shards, wave->row_scratch_bytes,
                          p.first_position + dst_row + 1u, group.x, group.y, tid, lane, hist);
}

kernel void sparse_select_thresh_indirect(device uchar *scratch [[buffer(0)]],
                                          device const SparseLiteFallbackWave *wave [[buffer(1)]],
                                          constant SparseLiteParams &p [[buffer(2)]],
                                          uint row [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= wave->wave_rows) return;
  threadgroup uint sg_sums[8];
  sparse_select_thresh_core(scratch, p.top_k, wave->shards, wave->row_scratch_bytes, row, tid, lane, sg, sg_sums);
}

kernel void sparse_select_refine_hist_indirect(device const float *scores [[buffer(0)]],
                                               device uchar *scratch [[buffer(1)]],
                                               device const uint *fallback_rows [[buffer(2)]],
                                               device const SparseLiteFallbackWave *wave [[buffer(3)]],
                                               constant SparseLiteParams &p [[buffer(4)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
  if (group.y >= wave->wave_rows || group.x >= wave->shards) return;
  const uint dst_row = fallback_rows[wave->wave_base + group.y];
  threadgroup atomic_uint hist[2][SPARSE_SELECT_BINS];
  sparse_select_refine_hist_core(scores, scratch, p.score_stride, wave->shards, wave->row_scratch_bytes,
                                 p.first_position + dst_row + 1u, group.x, group.y, tid, hist);
}

kernel void sparse_select_refine_thresh_indirect(device uchar *scratch [[buffer(0)]],
                                                 device const float *scores [[buffer(1)]],
                                                 device const uint *fallback_rows [[buffer(2)]],
                                                 device const SparseLiteFallbackWave *wave [[buffer(3)]],
                                                 constant SparseLiteParams &p [[buffer(4)]],
                                                 uint row [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]],
                                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= wave->wave_rows) return;
  const uint dst_row = fallback_rows[wave->wave_base + row];
  threadgroup uint sg_sums[8];
  threadgroup atomic_uint low_hist[kLowBins];
  sparse_select_refine_thresh_core(scratch, scores, p.score_stride, p.first_position + dst_row + 1u, wave->shards,
                                   wave->row_scratch_bytes, row, tid, lane, sg, sg_sums, low_hist);
}

kernel void sparse_select_gather_indirect(device const float *scores [[buffer(0)]],
                                          device uint *positions [[buffer(1)]],
                                          device uchar *scratch [[buffer(2)]],
                                          device const uint *fallback_rows [[buffer(3)]],
                                          device const SparseLiteFallbackWave *wave [[buffer(4)]],
                                          constant SparseLiteParams &p [[buffer(5)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
  if (group.y >= wave->wave_rows || group.x >= wave->shards) return;
  const uint dst_row = fallback_rows[wave->wave_base + group.y];
  sparse_select_gather_core(scores, positions, scratch, p.score_stride, p.top_k, wave->shards, wave->row_scratch_bytes,
                            p.first_position + dst_row + 1u, dst_row, group.x, group.y, tid, lane);
}

kernel void sparse_select_finalize_indirect(device uint *positions [[buffer(0)]],
                                            device uchar *scratch [[buffer(1)]],
                                            device const uint *fallback_rows [[buffer(2)]],
                                            device const SparseLiteFallbackWave *wave [[buffer(3)]],
                                            constant SparseLiteParams &p [[buffer(4)]],
                                            uint row [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= wave->wave_rows) return;
  const uint dst_row = fallback_rows[wave->wave_base + row];
  threadgroup SparseSelectScratch tg;
  threadgroup uint sort_buf[SPARSE_KEYS];
  sparse_select_finalize_core(positions, scratch, p.top_k, wave->shards, wave->row_scratch_bytes,
                              p.first_position + dst_row + 1u, dst_row, row, tid, lane, sg, tg, sort_buf);
}

kernel void sparse_select_tokens(device const float *scores [[buffer(0)]],
                                 device uint *positions [[buffer(1)]],
                                 constant SparseSelectParams &p [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint group [[simdgroup_index_in_threadgroup]]) {
  static_assert(SPARSE_SELECT_THREADS == 256);
  threadgroup SparseSelectScratch scratch;
  sparse_select(scores + ulong(row) * p.score_stride, positions + ulong(row) * p.top_k,
                p.first_position + row + 1, p.top_k, scratch, tid, lane, group);
}

kernel void sparse_select_tokens_batch(device const float *scores [[buffer(0)]],
                                       device uint *positions [[buffer(1)]],
                                       constant SparseBatchSelectParams &p [[buffer(2)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint group [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseSelectScratch scratch;
  sparse_select(scores + ulong(row) * p.score_stride, positions + ulong(p.dst_rows[row]) * p.top_k,
                p.lengths[row], p.top_k, scratch, tid, lane, group);
}

kernel void sparse_select_hist(device const float *scores [[buffer(0)]],
                               device uchar *scratch [[buffer(1)]],
                               constant SparseSelectParams &p [[buffer(2)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[2][SPARSE_SELECT_BINS];
  sparse_select_hist_core(scores, scratch, p.score_stride, p.shards, p.row_scratch_bytes,
                          p.first_position + group.y + 1u, group.x, group.y, tid, lane, hist);
}

kernel void sparse_select_hist_batch(device const float *scores [[buffer(0)]],
                                     device uchar *scratch [[buffer(1)]],
                                     constant SparseBatchSelectParams &p [[buffer(2)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[2][SPARSE_SELECT_BINS];
  sparse_select_hist_core(scores, scratch, p.score_stride, p.shards, p.row_scratch_bytes,
                          p.lengths[group.y], group.x, group.y, tid, lane, hist);
}

kernel void sparse_select_thresh(device uchar *scratch [[buffer(0)]],
                                 constant SparseSelectParams &p [[buffer(1)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_sums[8];
  sparse_select_thresh_core(scratch, p.top_k, p.shards, p.row_scratch_bytes, row, tid, lane, sg, sg_sums);
}

kernel void sparse_select_thresh_batch(device uchar *scratch [[buffer(0)]],
                                       constant SparseBatchSelectParams &p [[buffer(1)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_sums[8];
  sparse_select_thresh_core(scratch, p.top_k, p.shards, p.row_scratch_bytes, row, tid, lane, sg, sg_sums);
}

kernel void sparse_select_refine_hist(device const float *scores [[buffer(0)]],
                                      device uchar *scratch [[buffer(1)]],
                                      constant SparseSelectParams &p [[buffer(2)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[2][SPARSE_SELECT_BINS];
  sparse_select_refine_hist_core(scores, scratch, p.score_stride, p.shards, p.row_scratch_bytes,
                                 p.first_position + group.y + 1u, group.x, group.y, tid, hist);
}

kernel void sparse_select_refine_hist_batch(device const float *scores [[buffer(0)]],
                                            device uchar *scratch [[buffer(1)]],
                                            constant SparseBatchSelectParams &p [[buffer(2)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[2][SPARSE_SELECT_BINS];
  sparse_select_refine_hist_core(scores, scratch, p.score_stride, p.shards, p.row_scratch_bytes,
                                 p.lengths[group.y], group.x, group.y, tid, hist);
}

kernel void sparse_select_refine_thresh(device uchar *scratch [[buffer(0)]],
                                        device const float *scores [[buffer(1)]],
                                        constant SparseSelectParams &p [[buffer(2)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_sums[8];
  threadgroup atomic_uint low_hist[kLowBins];
  sparse_select_refine_thresh_core(scratch, scores, p.score_stride, p.first_position + row + 1u, p.shards,
                                   p.row_scratch_bytes, row, tid, lane, sg, sg_sums, low_hist);
}

kernel void sparse_select_refine_thresh_batch(device uchar *scratch [[buffer(0)]],
                                              device const float *scores [[buffer(1)]],
                                              constant SparseBatchSelectParams &p [[buffer(2)]],
                                              uint row [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_sums[8];
  threadgroup atomic_uint low_hist[kLowBins];
  sparse_select_refine_thresh_core(scratch, scores, p.score_stride, p.lengths[row], p.shards, p.row_scratch_bytes,
                                   row, tid, lane, sg, sg_sums, low_hist);
}

kernel void sparse_select_gather(device const float *scores [[buffer(0)]],
                                 device uint *positions [[buffer(1)]],
                                 device uchar *scratch [[buffer(2)]],
                                 constant SparseSelectParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  sparse_select_gather_core(scores, positions, scratch, p.score_stride, p.top_k, p.shards, p.row_scratch_bytes,
                            p.first_position + group.y + 1u, group.y, group.x, group.y, tid, lane);
}

kernel void sparse_select_gather_batch(device const float *scores [[buffer(0)]],
                                       device uint *positions [[buffer(1)]],
                                       device uchar *scratch [[buffer(2)]],
                                       constant SparseBatchSelectParams &p [[buffer(3)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  sparse_select_gather_core(scores, positions, scratch, p.score_stride, p.top_k, p.shards, p.row_scratch_bytes,
                            p.lengths[group.y], p.dst_rows[group.y], group.x, group.y, tid, lane);
}

kernel void sparse_select_finalize(device uint *positions [[buffer(0)]],
                                   device uchar *scratch [[buffer(1)]],
                                   constant SparseSelectParams &p [[buffer(2)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseSelectScratch tg;
  threadgroup uint sort_buf[SPARSE_KEYS];
  sparse_select_finalize_core(positions, scratch, p.top_k, p.shards, p.row_scratch_bytes,
                              p.first_position + row + 1u, row, row, tid, lane, sg, tg, sort_buf);
}

kernel void sparse_select_finalize_batch(device uint *positions [[buffer(0)]],
                                         device uchar *scratch [[buffer(1)]],
                                         constant SparseBatchSelectParams &p [[buffer(2)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseSelectScratch tg;
  threadgroup uint sort_buf[SPARSE_KEYS];
  sparse_select_finalize_core(positions, scratch, p.top_k, p.shards, p.row_scratch_bytes,
                              p.lengths[row], p.dst_rows[row], row, tid, lane, sg, tg, sort_buf);
}

// FP8 E4M3FN with per-128-channel UE8M0 power-of-two scale.
inline uchar encode_fp8_e4m3(float v) {
  const uint sign = v < 0.0f ? 0x80u : 0u;
  const float a = min(abs(v), 448.0f);
  if (a < 0x1p-6f) {
    const uint q = uint(rint(a * 512.0f));
    return uchar(sign | q);
  }
  const int e = int(floor(log2(a)));
  const float step = exp2(float(e - 3));
  const uint q = uint(rint(a / step));
  if (q >= 16u) {
    const uint exp_bits = uint(min(e + 8, 15));
    return uchar(sign | (exp_bits << 3));
  }
  return uchar(sign | (uint(e + 7) << 3) | (q - 8u));
}

inline float decode_fp8_e4m3(uchar code) {
  const uint e = (code >> 3) & 15u;
  const uint m = code & 7u;
  const uint normal_bits = ((e + 120u) << 23) | (m << 20);
  const float mag = e ? as_type<float>(normal_bits) : (float(m) * 0x1p-9f);
  return as_type<float>(as_type<uint>(mag) | (uint(code & 0x80u) << 24));
}

inline float4 decode_fp8_e4m3_4(uint packed, float scale) {
  return float4(decode_fp8_e4m3(uchar(packed)), decode_fp8_e4m3(uchar(packed >> 8)),
                decode_fp8_e4m3(uchar(packed >> 16)), decode_fp8_e4m3(uchar(packed >> 24))) *
         scale;
}

inline bfloat4 decode_fp8_e4m3_bf16_4(uint packed, uint s_exp) {
  return bfloat4(decode_fp8_e4m3_4(packed, as_type<float>(s_exp << 23)));
}

// Quantize BF16 rows into paged FP8 E4M3 codes and 1-byte UE8M0 scales per
// 128 channels (halving index and target KV cache traffic and memory).
kernel void sparse_quantize_fp8(device const bfloat *input [[buffer(0)]], device uchar *output [[buffer(1)]],
                                device uchar *scales [[buffer(2)]], device const uint *pages [[buffer(3)]],
                                constant SparseRows &p [[buffer(4)]], uint i [[thread_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[4];
  const float value = float(input[i]);
  const float peak = simd_max(abs(value));
  if (!lane) peaks[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float maximum = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
  const int scale_exp = clamp(int(ceil(log2(max(maximum, 1e-10f) / 448.0f))) + 127, 1, 254);
  const float scale = as_type<float>(uint(scale_exp) << 23);
  const uint row = i / p.score_stride;
  const uint col = i % p.score_stride;
  const uint slot = sparse_address(pages, p.first_position + row + p.slot_bias);
  output[ulong(slot) * p.score_stride + col] = encode_fp8_e4m3(value / scale);
  if (!tid) scales[ulong(slot) * (p.score_stride / 128u) + (col / 128u)] = uchar(scale_exp);
}

// Batched multi-lane FP8 quantization into per-lane paged KV/index caches.
kernel void sparse_quantize_fp8_batch(device const bfloat *input [[buffer(0)]], device uchar *output [[buffer(1)]],
                                      device uchar *scales [[buffer(2)]],
                                      constant SparseBatchRows &p [[buffer(3)]],
                                      constant ulong *page_tables [[buffer(4)]], uint i [[thread_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[4];
  const float value = float(input[i]);
  const float peak = simd_max(abs(value));
  if (!lane) peaks[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float maximum = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
  const int scale_exp = clamp(int(ceil(log2(max(maximum, 1e-10f) / 448.0f))) + 127, 1, 254);
  const float scale = as_type<float>(uint(scale_exp) << 23);
  const uint row = i / p.score_stride;
  const uint col = i % p.score_stride;
  const SparseRowMeta rm = p.row[row];
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  const uint slot = sparse_address(pages, rm.position + p.slot_bias);
  output[ulong(slot) * p.score_stride + col] = encode_fp8_e4m3(value / scale);
  if (!tid) scales[ulong(slot) * (p.score_stride / 128u) + (col / 128u)] = uchar(scale_exp);
}

// E4M3, rounded with a shared power-of-two scale per 128 channels (used for
// indexer queries, which stay BF16 for direct MPP matmul consumption).
kernel void sparse_round(device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
                         device const uint *pages [[buffer(2)]], constant SparseRows &p [[buffer(3)]],
                         uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[4];
  const float value = float(input[i]);
  const float peak = simd_max(abs(value));
  if (!lane) peaks[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float maximum = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
  const float scale = exp2(ceil(log2(max(maximum, 1e-10f) / 448.0f)));
  const float unscaled = value / scale;
  const float step = exp2(max(-9.0f, floor(log2(max(abs(unscaled), 0x1p-6f))) - 3.0f));
  const uint slot = p.rows ? sparse_address(pages, p.first_position + i / p.score_stride + p.slot_bias) * p.score_stride +
                             i % p.score_stride : i;
  output[slot] = bfloat(rint(unscaled / step) * step * scale);
}

// One SIMD group per 128-channel vector. Quantize against the actual stored
// scale: FP16 for the paged key, FP32 for each temporary query head.
template <class Scale>
inline void quantize_index(float4 x, device char4 *codes, device Scale *scales, uint slot, uint lane) {
  const float4 a = abs(x);
  const float peak = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
  float scale = peak > 0x1p-100f ? peak / 127.0f : 0.0f;
  if constexpr (sizeof(Scale) == sizeof(half)) scale = min(scale, float(65504.0h));
  const Scale s = Scale(scale);
  if (!lane) scales[slot] = s;
  codes[slot * 32 + lane] = s == 0 ? char4(0) : char4(clamp(rint(x / float(s)), -127.0f, 127.0f));
}

kernel void quantize_index_q(device const bfloat4 *input [[buffer(0)]], device char4 *q [[buffer(1)]],
                             device float *scales [[buffer(2)]], uint head [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  quantize_index(float4(input[head * 32 + lane]), q, scales, head, lane);
}

kernel void quantize_index_k(device const bfloat4 *input [[buffer(0)]], device char4 *keys [[buffer(1)]],
                             device half *scales [[buffer(2)]], device const uint *pages [[buffer(3)]],
                             constant SparseRows &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = sparse_address(pages, p.first_position + row + p.slot_bias);
  quantize_index(float4(input[row * 32 + lane]), keys, scales, slot, lane);
}

kernel void quantize_index_k_batch(device const bfloat4 *input [[buffer(0)]], device char4 *keys [[buffer(1)]],
                                   device half *scales [[buffer(2)]], constant SparseBatchRows &p [[buffer(3)]],
                                   constant ulong *page_tables [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  const SparseRowMeta rm = p.row[row];
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  const uint slot = sparse_address(pages, rm.position + p.slot_bias);
  quantize_index(float4(input[rm.src_row * 32 + lane]), keys, scales, slot, lane);
}

// Single-row and batched decode share the same register dot products.
template <class Scale>
__attribute__((always_inline)) inline void
sparse_score_row(device const bfloat *queries, device const uchar *keys, device const Scale *key_scales,
                 device const bfloat *weights, device float *scores, device const uint *pages,
                 uint key0, uint end, uint slot_bias, uint lane, uint sg) {
  if (key0 >= end) return;
  const uint block_keys = min(32u, end - key0);
  constexpr float kInvSqrt = 1.0f / 22.627416997969522f;
  device const bfloat4 *qr = reinterpret_cast<device const bfloat4 *>(queries);
  const float4 q0 = float4(qr[0 * 32 + lane]);
  const float4 q1 = float4(qr[1 * 32 + lane]);
  const float4 q2 = float4(qr[2 * 32 + lane]);
  const float4 q3 = float4(qr[3 * 32 + lane]);
  const float w0 = float(weights[0]) * kInvSqrt;
  const float w1 = float(weights[1]) * kInvSqrt;
  const float w2 = float(weights[2]) * kInvSqrt;
  const float w3 = float(weights[3]) * kInvSqrt;
  for (uint j = 0; j < 8; ++j) {
    const uint k_local = sg * 8 + j;
    if (k_local >= block_keys) break;
    const uint slot = sparse_address(pages, key0 + k_local + slot_bias);
    const uint packed = reinterpret_cast<device const uint *>(keys + ulong(slot) * SPARSE_INDEX_WIDTH)[lane];
    float4 kv;
    if constexpr (is_same_v<Scale, half>)
      kv = float4(as_type<char4>(packed)) * float(key_scales[slot]);
    else
      kv = decode_fp8_e4m3_4(packed, as_type<float>(uint(key_scales[slot]) << 23));
    const float d0 = simd_sum(dot(q0, kv));
    const float d1 = simd_sum(dot(q1, kv));
    const float d2 = simd_sum(dot(q2, kv));
    const float d3 = simd_sum(dot(q3, kv));
    if (!lane)
      scores[key0 + k_local] = max(0.0f, d0) * w0 + max(0.0f, d1) * w1 + max(0.0f, d2) * w2 + max(0.0f, d3) * w3;
  }
}

template <class Scale>
kernel void sparse_token_scores_row1(device const bfloat *queries [[buffer(0)]],
                                     device const uchar *keys [[buffer(1)]],
                                     device const Scale *key_scales [[buffer(2)]],
                                     device const bfloat *weights [[buffer(3)]],
                                     device float *scores [[buffer(4)]],
                                     device const uint *pages [[buffer(5)]],
                                     constant SparseRows &p [[buffer(6)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  sparse_score_row(queries, keys, key_scales, weights, scores, pages, group * 32, p.first_position + 1,
                   p.slot_bias, lane, sg);
}

template <class Scale>
using SparseRowKernel = void(device const bfloat *, device const uchar *, device const Scale *, device const bfloat *,
                             device float *, device const uint *, constant SparseRows &, uint, uint, uint);
template [[host_name("sparse_token_scores_row1")]] kernel SparseRowKernel<uchar> sparse_token_scores_row1<uchar>;
template [[host_name("sparse_token_scores_row1_i8")]] kernel SparseRowKernel<half> sparse_token_scores_row1<half>;

// Batched multi-lane indexer scorer for sparse decode rows (up to 32 rows across
// all active lanes in 1 dispatch): grid = {ceil(maxEnd/32), sparseRows, 1}.
template <class Scale>
kernel void sparse_token_scores_batch(device const bfloat *queries [[buffer(0)]],
                                      device const uchar *keys [[buffer(1)]],
                                      device const Scale *key_scales [[buffer(2)]],
                                      device const bfloat *weights [[buffer(3)]],
                                      device float *scores [[buffer(4)]],
                                      constant SparseBatchRows &p [[buffer(5)]],
                                      constant ulong *page_tables [[buffer(6)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint s = group.y;
  if (s >= p.total_rows) return;
  const SparseRowMeta rm = p.row[s];
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  const uint head = rm.src_row * SPARSE_INDEX_HEADS;
  device float *row = scores + ulong(s) * p.score_stride;
  const uint key = group.x * 32 + lane;
  if (!sg && key > rm.position && key < p.score_stride) row[key] = -INFINITY;
  sparse_score_row(queries + head * SPARSE_INDEX_WIDTH, keys, key_scales, weights + head, row, pages,
                   group.x * 32, rm.position + 1, p.slot_bias, lane, sg);
}

template <class Scale>
using SparseBatchKernel = void(device const bfloat *, device const uchar *, device const Scale *, device const bfloat *,
                               device float *, constant SparseBatchRows &, constant ulong *, uint2, uint, uint);
template [[host_name("sparse_token_scores_batch")]] kernel SparseBatchKernel<uchar> sparse_token_scores_batch<uchar>;
template [[host_name("sparse_token_scores_batch_i8")]] kernel SparseBatchKernel<half> sparse_token_scores_batch<half>;

// Multi-row decode / small-batch indexer scorer (rows >= 2): 4 query rows x 4
// heads = 16 query vectors against 64 keys in one 16x64x128 MPP matmul.
struct SparseScoreDecodeTile {
  alignas(16) bfloat q[4 * SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH];
  union {
    alignas(16) bfloat k[64 * SPARSE_INDEX_WIDTH];
    alignas(16) float prod[4 * SPARSE_INDEX_HEADS * 64];
  };
  uint slots[64];
};

template <class Scale>
__attribute__((always_inline)) inline void
sparse_score_tile(device const bfloat *queries, device const uchar *keys, device const Scale *key_scales,
                  device const bfloat *weights, device float *scores, device const uint *pages,
                  uint base_pos, uint live, uint stride, uint slot_bias, uint key0, uint tid,
                  threadgroup SparseScoreDecodeTile &tile) {
  const uint end = base_pos + live;
  if (key0 >= end) {
    for (uint i = tid; i < live * 64; i += 128)
      if (key0 + i % 64 < stride) scores[ulong(i / 64) * stride + key0 + i % 64] = -INFINITY;
    return;
  }

  // Load up to 4 query rows (4 * 512 / 8 = 256 uint4s = 2 per thread).
  for (uint i = tid; i < 4 * (SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH / 8); i += 128) {
    const uint r = i / 64;
    reinterpret_cast<threadgroup uint4 *>(tile.q)[i] =
        r < live ? reinterpret_cast<device const uint4 *>(queries)[i] : uint4(0);
  }
  if (tid < 64) {
    const uint key = key0 + tid;
    tile.slots[tid] = key < end ? sparse_address(pages, key + slot_bias) : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 64 * (SPARSE_INDEX_WIDTH / 16); i += 128) {
    const uint k_idx = i / 8;
    const uint vec = i % 8;
    threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(tile.k) + i * 4;
    if (key0 + k_idx < end) {
      const uint slot = tile.slots[k_idx];
      const uint4 packed = reinterpret_cast<device const uint4 *>(keys + ulong(slot) * SPARSE_INDEX_WIDTH)[vec];
      if constexpr (is_same_v<Scale, half>) {
        // INT8 is exact in BF16. Apply the shared positive scale after
        // the dot products instead of rounding scaled keys back to BF16.
#pragma unroll
        for (uint j = 0; j < 4; ++j) dst[j] = bfloat4(float4(as_type<char4>(packed[j])));
      } else {
        const uint s_exp = uint(key_scales[slot]);
#pragma unroll
        for (uint j = 0; j < 4; ++j) dst[j] = decode_fp8_e4m3_bf16_4(packed[j], s_exp);
      }
    } else {
      dst[0] = bfloat4(bfloat(0.0f));
      dst[1] = bfloat4(bfloat(0.0f));
      dst[2] = bfloat4(bfloat(0.0f));
      dst[3] = bfloat4(bfloat(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto q_t = tensor(tile.q, dextents<int, 2>{128, 16}, array<int, 2>{1, 128}).template slice<128, 16>(0, 0);
  auto k_t = tensor(tile.k, dextents<int, 2>{128, 64}, array<int, 2>{1, 128}).template slice<128, 64>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(q_t), decltype(k_t), float>();
  op.run(q_t, k_t, acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    tile.prod[idx[1] * 64 + idx[0]] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr float kInvSqrt = 1.0f / 22.627416997969522f;
  for (uint i = tid; i < live * 64; i += 128) {
    const uint r = i / 64, k_local = i % 64;
    const uint key = key0 + k_local;
    if (key >= stride) continue;
    if (key > base_pos + r) {
      scores[ulong(r) * stride + key] = -INFINITY;
      continue;
    }
    float sum = 0.0f;
#pragma unroll
    for (uint h = 0; h < SPARSE_INDEX_HEADS; ++h)
      sum += max(0.0f, tile.prod[(r * SPARSE_INDEX_HEADS + h) * 64 + k_local]) *
             float(weights[r * SPARSE_INDEX_HEADS + h]);
    if constexpr (is_same_v<Scale, half>) sum *= float(key_scales[tile.slots[k_local]]);
    scores[ulong(r) * stride + key] = sum * kInvSqrt;
  }
}

template <class Scale>
kernel void sparse_token_scores_decode(device const bfloat *queries [[buffer(0)]],
                                       device const uchar *keys [[buffer(1)]],
                                       device const Scale *key_scales [[buffer(2)]],
                                       device const bfloat *weights [[buffer(3)]],
                                       device float *scores [[buffer(4)]],
                                       device const uint *pages [[buffer(5)]],
                                       constant SparseRows &p [[buffer(6)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup SparseScoreDecodeTile tile;
  const uint row = group.y * 4;
  if (row >= p.rows) return;
  const uint head = row * SPARSE_INDEX_HEADS;
  sparse_score_tile(queries + head * SPARSE_INDEX_WIDTH, keys, key_scales, weights + head,
                    scores + ulong(row) * p.score_stride, pages, p.first_position + row, min(4u, p.rows - row),
                    p.score_stride, p.slot_bias, group.x * 64, tid, tile);
}

// Each descriptor starts a contiguous run from one page table. Its pad
// holds the first compact score row; dense rows have no score storage.
template <class Scale>
kernel void sparse_token_scores_verify(device const bfloat *queries [[buffer(0)]],
                                       device const uchar *keys [[buffer(1)]],
                                       device const Scale *key_scales [[buffer(2)]],
                                       device const bfloat *weights [[buffer(3)]],
                                       device float *scores [[buffer(4)]],
                                       constant SparseBatchRows &p [[buffer(5)]],
                                       constant ulong *page_tables [[buffer(6)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup SparseScoreDecodeTile tile;
  const SparseRowMeta rm = p.row[group.y];
  const uint next = group.y + 1 < grid.y ? p.row[group.y + 1].pad : p.total_rows;
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  const uint head = rm.src_row * SPARSE_INDEX_HEADS;
  sparse_score_tile(queries + head * SPARSE_INDEX_WIDTH, keys, key_scales, weights + head,
                    scores + ulong(rm.pad) * p.score_stride, pages, rm.position, next - rm.pad, p.score_stride,
                    p.slot_bias, group.x * 64, tid, tile);
}

template <class Scale>
using SparseVerifyKernel = void(device const bfloat *, device const uchar *, device const Scale *, device const bfloat *,
                                device float *, constant SparseBatchRows &, constant ulong *, uint2, uint2, uint);
template [[host_name("sparse_token_scores_verify")]] kernel SparseVerifyKernel<uchar> sparse_token_scores_verify<uchar>;
template [[host_name("sparse_token_scores_verify_i8")]] kernel SparseVerifyKernel<half> sparse_token_scores_verify<half>;

template <class Scale>
using SparseDecodeKernel = void(device const bfloat *, device const uchar *, device const Scale *, device const bfloat *,
                                device float *, device const uint *, constant SparseRows &, uint2, uint);
template [[host_name("sparse_token_scores_decode")]] kernel SparseDecodeKernel<uchar> sparse_token_scores_decode<uchar>;
template [[host_name("sparse_token_scores_decode_i8")]] kernel SparseDecodeKernel<half> sparse_token_scores_decode<half>;

// Prefill indexer scorer (rows >= 16): 16 query rows x 4 heads = 64 contiguous
// query vectors against 64 FP8 keys in one 64x64x128 MPP matmul.
struct SparseScorePrefillTile {
  union {
    alignas(16) bfloat k[64 * SPARSE_INDEX_WIDTH];
    alignas(16) float prod[64 * 64];
  };
  float w[16 * SPARSE_INDEX_HEADS];
  uint slots[64];
};

kernel void sparse_token_scores_prefill(device bfloat *queries [[buffer(0)]],
                                        device const uchar *keys [[buffer(1)]],
                                        device const uchar *key_scales [[buffer(2)]],
                                        device const bfloat *weights [[buffer(3)]],
                                        device float *scores [[buffer(4)]],
                                        device const uint *pages [[buffer(5)]],
                                        constant SparseRows &p [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup SparseScorePrefillTile tile;
  const uint row0 = min(group.y * 16, p.rows - 16);
  const uint key0 = group.x * 64;
  const uint end = p.first_position + row0 + 16;
  if (key0 >= end) return;

  constexpr float kInvSqrt = 1.0f / 22.627416997969522f;
  if (tid < 64) {
    const uint key = key0 + tid;
    tile.slots[tid] = key < end ? sparse_address(pages, key + p.slot_bias) : 0u;
    tile.w[tid] = float(weights[ulong(row0) * SPARSE_INDEX_HEADS + tid]) * kInvSqrt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 64 * (SPARSE_INDEX_WIDTH / 16); i += 128) {
    const uint k_idx = i / 8;
    const uint vec = i % 8;
    threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(tile.k) + i * 4;
    if (key0 + k_idx < end) {
      const uint slot = tile.slots[k_idx];
      const uint4 packed = reinterpret_cast<device const uint4 *>(keys + ulong(slot) * SPARSE_INDEX_WIDTH)[vec];
      const uint s_exp = uint(key_scales[slot]);
      dst[0] = decode_fp8_e4m3_bf16_4(packed.x, s_exp);
      dst[1] = decode_fp8_e4m3_bf16_4(packed.y, s_exp);
      dst[2] = decode_fp8_e4m3_bf16_4(packed.z, s_exp);
      dst[3] = decode_fp8_e4m3_bf16_4(packed.w, s_exp);
    } else {
      dst[0] = bfloat4(bfloat(0.0f));
      dst[1] = bfloat4(bfloat(0.0f));
      dst[2] = bfloat4(bfloat(0.0f));
      dst[3] = bfloat4(bfloat(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto q_t = tensor(queries + ulong(row0) * SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH,
                    dextents<int, 2>{128, 64}, array<int, 2>{1, 128})
                 .template slice<128, 64>(0, 0);
  auto k_t = tensor(tile.k, dextents<int, 2>{128, 64}, array<int, 2>{1, 128}).template slice<128, 64>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(q_t), decltype(k_t), float>();
  op.run(q_t, k_t, acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    tile.prod[idx[1] * 64 + idx[0]] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 16 * 64; i += 128) {
    const uint r = i / 64, k_local = i % 64;
    if (key0 + k_local >= end) continue;
    float sum = 0.0f;
#pragma unroll
    for (uint h = 0; h < SPARSE_INDEX_HEADS; ++h)
      sum += max(0.0f, tile.prod[(r * SPARSE_INDEX_HEADS + h) * 64 + k_local]) *
             tile.w[r * SPARSE_INDEX_HEADS + h];
    scores[ulong(row0 + r) * p.score_stride + key0 + k_local] = sum;
  }
}

union SparseScoreInt8Tile {
  alignas(16) int8_t k[64 * SPARSE_INDEX_WIDTH];
  alignas(16) int prod[64 * 64];
};
static_assert(sizeof(SparseScoreInt8Tile) == 16384);

// One SIMD group loads 16 consecutive keys or 32 scales. Only aligned,
// unbiased spans are guaranteed to stay on one physical page.
inline uint sparse_span_slot(device const uint *pages, uint pos, uint end, uint bias, uint lane, uint offset) {
  static_assert(SPLASH_TARGET_KV_BLOCK_TOKENS == 32);
  if (bias) return pos < end ? sparse_address(pages, pos + bias) : 0;
  const uint base = !lane && pos < end ? sparse_address(pages, pos) : 0;
  return simd_broadcast_first(base) + offset;
}

namespace {

// Keep exact source order of FP32 multiplies and sums so score_i8_64 and all
// LiteTopK stages (sample, Q-blocked filter, fallback) produce bit-identical
// scores without fast-math reassociating kInvSqrt across key_scale.
__attribute__((always_inline)) inline float4 sparse_i8_row_weights(bfloat4 weight, float4 q_scale) {
#pragma clang fp reassociate(off)
  constexpr float kInvSqrt = 1.0f / 22.627416997969522f;
  return (float4(weight) * kInvSqrt) * q_scale;
}

__attribute__((always_inline)) inline int sparse_i8_dot4(char4 a, char4 b) {
  return int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w);
}

__attribute__((always_inline)) inline float sparse_i8_score(int d0, int d1, int d2, int d3, float4 w, float key_scale) {
#pragma clang fp reassociate(off)
  float sum = 0.0f;
  sum += float(max(0, d0)) * w.x;
  sum += float(max(0, d1)) * w.y;
  sum += float(max(0, d2)) * w.z;
  sum += float(max(0, d3)) * w.w;
  return sum * key_scale;
}

} // namespace

// 16 rows x 4 heads against 64 keys. The final partial tile reads the
// last 16 complete rows but only writes rows not covered by the prior tile.
kernel void score_i8_64(device int8_t *queries [[buffer(0)]], device const uint4 *keys [[buffer(1)]],
                        device const half *key_scales [[buffer(2)]], device const bfloat4 *weights [[buffer(3)]],
                        device float *scores [[buffer(4)]], device const uint *pages [[buffer(5)]],
                        constant SparseRows &p [[buffer(6)]], device const float4 *q_scales [[buffer(7)]],
                        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup SparseScoreInt8Tile tile;
  const uint row0 = min(group.y * 16, p.rows - 16);
  const uint end = p.first_position + row0 + 16;
  const uint key0 = group.x * 64;
  if (key0 >= end) return;
  const uint key = key0 + tid / 2;
  const uint slot = sparse_span_slot(pages, key, end, p.slot_bias, lane, lane / 2);
#pragma unroll
  for (uint j = 0; j < 4; ++j)
    reinterpret_cast<threadgroup uint4 *>(tile.k)[tid * 4 + j] =
        key < end ? keys[slot * 8 + (tid % 2) * 4 + j] : uint4(0);
  const uint col = tid % 64, pos = key0 + col;
  const uint scale_slot = sparse_span_slot(pages, pos, end, p.slot_bias, lane, lane);
  const float s = pos < end ? float(key_scales[scale_slot]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto q = tensor(queries + row0 * SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, extents<int, 128, 64>{});
  auto k = tensor(tile.k, extents<int, 128, 64>{});
  auto acc = op.template get_destination_cooperative_tensor<decltype(q), decltype(k), int>();
  op.run(q, k, acc);
  // All SIMD groups must finish reading K before the union holds products.
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto xy = acc.get_multidimensional_index(i);
    tile.prod[xy[1] * 64 + xy[0]] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (pos >= end) return;
#pragma unroll
  for (uint r = tid / 64; r < 16; r += 2) {
    if (row0 + r < group.y * 16) continue;
    // Load per-row head weights after the matmul barriers rather than keeping
    // a thread-local array live across barriers under macOS 27 shader validation.
    const float4 rw = sparse_i8_row_weights(weights[row0 + r], q_scales[row0 + r]);
    const uint base = r * SPARSE_INDEX_HEADS;
    scores[ulong(row0 + r) * p.score_stride + pos] = sparse_i8_score(
        tile.prod[(base + 0u) * 64u + col], tile.prod[(base + 1u) * 64u + col],
        tile.prod[(base + 2u) * 64u + col], tile.prod[(base + 3u) * 64u + col], rw, s);
  }
}

namespace {

// Two threads load one key and one of them loads its scale. No other
// threadgroup storage is needed for either LiteTopK matmul pass.
struct SparseLiteScoreTile {
  alignas(16) int8_t k[SPARSE_LITETOPK_TILE_KEYS * SPARSE_INDEX_WIDTH];
  float scales[SPARSE_LITETOPK_TILE_KEYS];
};
static_assert(sizeof(SparseLiteScoreTile) == 8448u);
static_assert(SPARSE_LITETOPK_SCORE_THREADS == 2u * SPARSE_LITETOPK_TILE_KEYS);
static_assert(SPARSE_LITETOPK_TILE_KEYS == 64u && SPARSE_INDEX_WIDTH == 128u && SPARSE_INDEX_HEADS == 4u);

__attribute__((always_inline)) inline void sparse_lite_load(threadgroup SparseLiteScoreTile &tile,
                                                            device const uint4 *keys, device const half *key_scales,
                                                            uint slot, uint tid, bool valid) {
#pragma unroll
  for (uint j = 0; j < 4; ++j)
    reinterpret_cast<threadgroup uint4 *>(tile.k)[tid * 4u + j] =
        valid ? keys[ulong(slot) * 8u + (tid % 2u) * 4u + j] : uint4(0);
  if (!(tid & 1u)) tile.scales[tid / 2u] = valid ? float(key_scales[slot]) : 0.0f;
}

// K x Q^T: each SIMD group owns four query rows. On Apple10/11 the
// MatmulLaneQuads destination has one run per key: elements 4i..4i+3
// hold all four heads of the same row, for key y + 8i. Apple9 holds
// two pairs instead, so adjacent lanes exchange the pair each lacks.
template <class Emit>
__attribute__((always_inline)) inline void
sparse_lite_rows(threadgroup SparseLiteScoreTile &tile, device int8_t *queries, device const bfloat4 *weights,
                 device const float4 *q_scales, uint first, uint end, uint sg, Emit emit) {
  constexpr auto desc = matmul2d_descriptor(64, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto k = tensor(tile.k, extents<int, 128, 64>{});
  using Query = decltype(tensor(queries, extents<int, 128, 16>{}));
  auto acc = op.template get_destination_cooperative_tensor<decltype(k), Query, int>();
  static_assert(MatmulLaneQuads::Run == SPARSE_INDEX_HEADS && MatmulLaneQuads::Stride == 16);
  const auto xy = acc.get_multidimensional_index(ushort(0));
  const auto zw = acc.get_multidimensional_index(ushort(2));
  const bool pairs = zw[0] == xy[0] + MatmulLanePairs::Stride;
  const bool upper = (xy[0] & 2) != 0;
  const uint row_in_sg = uint(upper ? zw[0] : xy[0]) / SPARSE_INDEX_HEADS;
  const uint col = uint(xy[1]);
  float scales[8];
#pragma unroll
  for (uint i = 0; i < 8u; ++i) scales[i] = tile.scales[col + 8u * i];

  for (uint start = first + sg * 4u; start < end; start += 16u) {
    // The last matmul still reads four complete rows. Its overlapping rows
    // participate in SIMD operations but must neither store nor reserve.
    const uint row0 = min(start, end - 4u);
    const uint row = row0 + row_in_sg;
    const float4 w = sparse_i8_row_weights(weights[row], q_scales[row]);
    auto q = tensor(queries + row0 * SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, extents<int, 128, 16>{});
    op.run(k, q, acc);
    uint score_keys[8];
#pragma unroll
    for (ushort i = 0; i < 8; ++i) {
      const ushort e = MatmulLaneQuads::element(i, 0, 1);
      int4 d = int4(acc[e], acc[e + 1], acc[e + 2], acc[e + 3]);
      if (pairs) {
        const int2 other = simd_shuffle_xor(upper ? d.xy : d.zw, 1u);
        d = upper ? int4(other, d.zw) : int4(d.xy, other);
      }
      score_keys[i] = sparse_score_key(sparse_i8_score(d.x, d.y, d.z, d.w, w, scales[i]));
    }
    emit(row0, row_in_sg, row >= start, col, score_keys);
  }
}

struct SparseLiteSampleEmit {
  device uint *samples;
  uint sample0;

  __attribute__((always_inline)) void operator()(uint row0, uint r, bool live, uint col,
                                                 thread const uint *scores) const {
    if (!live) return;
    const uint offset = (row0 + r) * SPARSE_LITETOPK_SAMPLES + sample0 + col;
#pragma unroll
    for (uint j = 0; j < 8u; ++j) samples[offset + 8u * j] = scores[j];
  }
};

struct SparseLiteFilterEmit {
  device const uint *thresholds;
  device atomic_uint *counts;
  device uint2 *cands;
  uint first_position;
  uint key0;
  uint lane;

  __attribute__((always_inline)) void operator()(uint row0, uint r, bool live, uint col,
                                                 thread const uint *scores) const {
    const uint row = row0 + r;
    const uint end = live ? first_position + row + 1u : 0u;
    const uint threshold = thresholds[row];
    uint mask = 0u;
#pragma unroll
    for (uint i = 0; i < 8u; ++i) {
      const uint pos = key0 + col + 8u * i;
      mask |= uint(pos < end && scores[i] >= threshold) << i;
    }

    // Eight lanes per row, each with eight keys: even the inclusive total
    // is at most 64, so neither reduction carries into the next row's byte.
    const uint shift = 8u * r;
    const uint packed = popcount(mask) << shift;
    const uint totals = simd_sum(packed);
    if (!totals) return;
    const uint prefix = simd_prefix_exclusive_sum(packed);
    uint base = 0u;
    if (lane < 4u) {
      const uint count = (totals >> (8u * lane)) & 255u;
      if (count) base = atomic_fetch_add_explicit(&counts[row0 + lane], count, memory_order_relaxed);
    }
    uint dst = simd_shuffle(base, ushort(r)) + ((prefix >> shift) & 255u);
#pragma unroll
    for (uint i = 0; i < 8u; ++i) {
      if ((mask & (1u << i)) && dst < SPARSE_LITETOPK_MAX_CANDS)
        cands[row * SPARSE_LITETOPK_MAX_CANDS + dst++] = uint2(scores[i], key0 + col + 8u * i);
    }
  }
};

} // namespace

// Stage 1a: one jittered key per stratum of the common causal prefix. The
// sample index depends on neither the query row nor the query tile.
kernel void sparse_lite_sample(device int8_t *queries [[buffer(0)]], device const uint4 *keys [[buffer(1)]],
                               device const half *key_scales [[buffer(2)]], device const bfloat4 *weights [[buffer(3)]],
                               device const uint *pages [[buffer(4)]], device const float4 *q_scales [[buffer(5)]],
                               device uint *samples [[buffer(6)]], constant SparseLiteParams &p [[buffer(7)]],
                               uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(SPARSE_LITETOPK_SAMPLES == 4096u);
  static_assert(SPARSE_LITETOPK_SAMPLE_ROWS % 16u == 0u);
  if (p.first_position + p.rows <= SPARSE_LITETOPK_MIN_STRIDE) return;
  const uint sample0 = group.x * SPARSE_LITETOPK_TILE_KEYS;
  const uint i = sample0 + tid / 2u;
  const uint len = p.first_position + 1u;
  const uint lo = uint((ulong(i) * len) >> 12);
  const uint hi = uint((ulong(i + 1u) * len) >> 12);
  uint h = (i * 0x9e3779b1u) ^ (p.first_position * 0x85ebca6bu);
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  const uint pos = lo + mulhi(h, hi - lo);
  const uint slot = sparse_address(pages, pos + p.slot_bias);
  threadgroup SparseLiteScoreTile tile;
  sparse_lite_load(tile, keys, key_scales, slot, tid, true);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint first = group.y * SPARSE_LITETOPK_SAMPLE_ROWS;
  const uint end = min(first + SPARSE_LITETOPK_SAMPLE_ROWS, p.rows);
  sparse_lite_rows(tile, queries, weights, q_scales, first, end, sg, SparseLiteSampleEmit{samples, sample0});
}

// Stage 1b: four radix passes over the 4096 sampled keys (16 KiB per row, L1-hot).
// Re-read samples each pass instead of keeping a thread-local array live across
// barriers under macOS 27 shader validation.
kernel void sparse_lite_threshold(device const uint *samples [[buffer(0)]], device uint *thresholds [[buffer(1)]],
                                  device uint *counts [[buffer(2)]], device uint *fallback_count [[buffer(3)]],
                                  constant SparseLiteParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(SPARSE_SELECT_THREADS == 256u);
  if (!tid) {
    counts[row] = 0u;
    if (!row) fallback_count[0] = 0u;
  }
  const uint len_r = p.first_position + row + 1u;
  if (len_r <= SPARSE_LITETOPK_MIN_STRIDE) {
    if (!tid) thresholds[row] = 0u;
    return;
  }
  threadgroup SparseSelectScratch scratch;
  constexpr uint per_thread = SPARSE_LITETOPK_SAMPLES / SPARSE_SELECT_THREADS;
  device const uint *row_samples = samples + ulong(row) * SPARSE_LITETOPK_SAMPLES + tid;

  const uint target_survivors = min(7168u, max(5504u, p.top_k + 4u * uint(sqrt(float(len_r)))));
  const uint q = clamp(uint((ulong(target_survivors) * SPARSE_LITETOPK_SAMPLES + len_r - 1u) / len_r),
                       1u, SPARSE_LITETOPK_SAMPLES);
  uint threshold = 0u, mask = 0u, wanted = q;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&scratch.bins[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < per_thread; ++i) {
      const uint key = row_samples[i * SPARSE_SELECT_THREADS];
      if ((key & mask) == threshold)
        atomic_fetch_add_explicit(&scratch.bins[(key >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(&scratch.bins[255u - tid], memory_order_relaxed);
    const uint above = sparse_prefix(count, scratch, lane, sg);
    if (above < wanted && above + count >= wanted) {
      scratch.digit = 255u - tid;
      scratch.remaining = wanted - above;
      scratch.count = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threshold |= scratch.digit << shift;
    mask |= 255u << shift;
    wanted = scratch.remaining;
  }
  if (!tid) thresholds[row] = threshold;
}

// Stage 2: one key tile per threadgroup, with independent SIMD groups
// filtering the whole query batch directly from their matmul registers.
kernel void sparse_lite_score_filter(device int8_t *queries [[buffer(0)]], device const uint4 *keys [[buffer(1)]],
                                     device const half *key_scales [[buffer(2)]],
                                     device const bfloat4 *weights [[buffer(3)]],
                                     device const uint *pages [[buffer(4)]],
                                     device const float4 *q_scales [[buffer(5)]],
                                     device const uint *thresholds [[buffer(6)]],
                                     device atomic_uint *counts [[buffer(7)]],
                                     device uint2 *cands [[buffer(8)]], constant SparseLiteParams &p [[buffer(9)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseLiteScoreTile tile;
  const uint key0 = group * SPARSE_LITETOPK_TILE_KEYS;
  const uint first_position = p.first_position;
  const uint max_end = first_position + p.rows;
  const uint key = key0 + tid / 2u;
  const uint slot = sparse_span_slot(pages, key, max_end, p.slot_bias, lane, lane / 2u);
  sparse_lite_load(tile, keys, key_scales, slot, tid, key < max_end);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  sparse_lite_rows(tile, queries, weights, q_scales, 0u, p.rows, sg,
                   SparseLiteFilterEmit{thresholds, counts, cands, first_position, key0, lane});
}

// LiteTopK Stage 3: Exact in-TG radix Top-K selection with earliest-position
// tie-breaking + bitonic position sort; records underfill/overflow rows for fallback.
kernel void sparse_lite_select(device const uint *counts [[buffer(0)]], device const uint2 *cands [[buffer(1)]],
                               device uint *positions [[buffer(2)]], device atomic_uint *fallback_count [[buffer(3)]],
                               device uint *fallback_rows [[buffer(4)]], constant SparseLiteParams &p [[buffer(5)]],
                               uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  const uint count = counts[row];
  if (count < p.top_k || count > SPARSE_LITETOPK_MAX_CANDS) {
    if (!tid) {
      const uint idx = atomic_fetch_add_explicit(fallback_count, 1u, memory_order_relaxed);
      fallback_rows[idx] = row;
    }
    return;
  }

  threadgroup SparseSelectScratch tg;
  threadgroup uint sort_buf[SPARSE_KEYS];
  device const uint2 *row_cands = cands + ulong(row) * SPARSE_LITETOPK_MAX_CANDS;

  uint threshold = 0u, mask = 0u, rem = p.top_k;
  bool all = false;
  for (int shift = 24; shift >= 0 && !all; shift -= 8) {
    atomic_store_explicit(&tg.bins[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += SPARSE_SELECT_THREADS) {
      const uint key = row_cands[i].x;
      if ((key & mask) == threshold)
        atomic_fetch_add_explicit(&tg.bins[(key >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bin_cnt = atomic_load_explicit(&tg.bins[255u - tid], memory_order_relaxed);
    const uint above = sparse_prefix(bin_cnt, tg, lane, sg);
    if (above < rem && above + bin_cnt >= rem) {
      tg.digit = 255u - tid;
      tg.remaining = rem - above;
      tg.count = bin_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threshold |= tg.digit << shift;
    mask |= 255u << shift;
    rem = tg.remaining;
    all = (rem == tg.count);
  }

  uint tie_prefix = 0u, tie_mask = 0u;
  if (!all) {
    uint tie_rem = rem;
    bool tie_all = false;
    for (int shift = 24; shift >= 0 && !tie_all; shift -= 8) {
      atomic_store_explicit(&tg.bins[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < count; i += SPARSE_SELECT_THREADS) {
        const uint2 entry = row_cands[i];
        if ((entry.x & mask) == threshold) {
          const uint inv_pos = ~entry.y;
          if ((inv_pos & tie_mask) == tie_prefix)
            atomic_fetch_add_explicit(&tg.bins[(inv_pos >> shift) & 255u], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint bin_cnt = atomic_load_explicit(&tg.bins[255u - tid], memory_order_relaxed);
      const uint above = sparse_prefix(bin_cnt, tg, lane, sg);
      if (above < tie_rem && above + bin_cnt >= tie_rem) {
        tg.digit = 255u - tid;
        tg.remaining = tie_rem - above;
        tg.count = bin_cnt;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tie_prefix |= tg.digit << shift;
      tie_mask |= 255u << shift;
      tie_rem = tg.remaining;
      tie_all = (tie_rem == tg.count);
    }
  }

  uint n_pow2 = 1u;
  while (n_pow2 < p.top_k) n_pow2 <<= 1;
  for (uint i = tid; i < n_pow2; i += SPARSE_SELECT_THREADS) sort_buf[i] = UINT_MAX;
  if (!tid) atomic_store_explicit(&tg.bins[0], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint full_iters = (count + SPARSE_SELECT_THREADS - 1u) / SPARSE_SELECT_THREADS;
  for (uint it = 0u; it < full_iters; ++it) {
    const uint i = it * SPARSE_SELECT_THREADS + tid;
    bool take = false;
    uint pos = 0u;
    if (i < count) {
      const uint2 entry = row_cands[i];
      const uint km = entry.x & mask;
      take = (km > threshold) || (km == threshold && (all || ((~entry.y) & tie_mask) >= tie_prefix));
      pos = entry.y;
    }
    const uint vote = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (vote) {
      uint base = 0u;
      if (!lane) base = atomic_fetch_add_explicit(&tg.bins[0], popcount(vote), memory_order_relaxed);
      base = simd_broadcast_first(base);
      if (take) {
        const uint dst = base + popcount(vote & ((1u << lane) - 1u));
        if (dst < p.top_k) sort_buf[dst] = pos;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bitonic_sort_2048(sort_buf, n_pow2, tid, lane, sg);
  device uint *out = positions + ulong(row) * p.top_k;
  for (uint i = tid; i < p.top_k; i += SPARSE_SELECT_THREADS) out[i] = sort_buf[i];
}

// LiteTopK Stage 4a: Plan indirect fallback grids per wave (all zero when no row fails).
kernel void sparse_lite_fallback_plan(device const uint *fallback_count [[buffer(0)]],
                                      device SparseLiteFallbackWave *waves [[buffer(1)]],
                                      constant SparseLiteParams &p [[buffer(2)]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  static_assert(sizeof(SparseLiteFallbackWave) == 56u);
  const uint num_waves = (p.rows + p.fallback_cap - 1u) / p.fallback_cap;
  if (lane >= num_waves) return;
  const uint total_fb = min(fallback_count[0], p.rows);
  const uint wave_base = lane * p.fallback_cap;
  const uint wave_rows = total_fb > wave_base ? min(p.fallback_cap, total_fb - wave_base) : 0u;
  device SparseLiteFallbackWave &w = waves[lane];
  w.wave_base = wave_base;
  w.wave_rows = wave_rows;
  w.pad = 0u;
  if (!wave_rows) {
    w.score_grid[0] = 0u;
    w.score_grid[1] = 0u;
    w.score_grid[2] = 1u;
    w.shard_grid[0] = 0u;
    w.shard_grid[1] = 0u;
    w.shard_grid[2] = 1u;
    w.row_grid[0] = 0u;
    w.row_grid[1] = 0u;
    w.row_grid[2] = 1u;
    w.shards = 1u;
    w.row_scratch_bytes = 0u;
    return;
  }
  const uint end_keys = p.first_position + p.rows;
  const uint per_row_cap = max(1u, 256u / wave_rows);
  const uint by_length = min(SPARSE_SELECT_MAX_SHARDS, (end_keys + 4095u) / 4096u);
  const uint shards = clamp(min(by_length, per_row_cap), 1u, SPARSE_SELECT_MAX_SHARDS);
  w.shards = shards;
  w.row_scratch_bytes = SPARSE_SELECT_HEADER_BYTES + shards * SPARSE_SELECT_BINS * sizeof(uint) +
                        SPARSE_SELECT_MAX_CANDS * 2u * sizeof(uint);
  w.score_grid[0] = (end_keys + 63u) / 64u;
  w.score_grid[1] = wave_rows;
  w.score_grid[2] = 1u;
  w.shard_grid[0] = shards;
  w.shard_grid[1] = wave_rows;
  w.shard_grid[2] = 1u;
  w.row_grid[0] = wave_rows;
  w.row_grid[1] = 1u;
  w.row_grid[2] = 1u;
}

// LiteTopK Stage 4b: Bit-exact INT8 fallback scorer for only the failed rows in a wave.
kernel void sparse_lite_fallback_score(device const int8_t *queries [[buffer(0)]],
                                       device const int8_t *keys [[buffer(1)]],
                                       device const half *key_scales [[buffer(2)]],
                                       device const bfloat4 *weights [[buffer(3)]],
                                       device float *scores [[buffer(4)]],
                                       device const uint *pages [[buffer(5)]],
                                       device const float4 *q_scales [[buffer(6)]],
                                       device const uint *fallback_rows [[buffer(7)]],
                                       device const SparseLiteFallbackWave *wave [[buffer(8)]],
                                       constant SparseLiteParams &p [[buffer(9)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= wave->wave_rows) return;
  const uint row = fallback_rows[wave->wave_base + group.y];
  const uint key0 = group.x * 64u;
  const uint end = p.first_position + row + 1u;
  if (key0 >= end) return;

  device const char4 *q_row =
      reinterpret_cast<device const char4 *>(queries + ulong(row) * SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH);
  const char4 q0 = q_row[0u * 32u + lane];
  const char4 q1 = q_row[1u * 32u + lane];
  const char4 q2 = q_row[2u * 32u + lane];
  const char4 q3 = q_row[3u * 32u + lane];
  const float4 w = sparse_i8_row_weights(weights[row], q_scales[row]);

  const uint block_keys = min(64u, end - key0);
  for (uint j = 0u; j < 16u; ++j) {
    const uint k_local = sg * 16u + j;
    if (k_local >= block_keys) break;
    const uint pos = key0 + k_local;
    const uint slot = sparse_address(pages, pos + p.slot_bias);
    const char4 kv = reinterpret_cast<device const char4 *>(keys + ulong(slot) * SPARSE_INDEX_WIDTH)[lane];
    const int d0 = simd_sum(sparse_i8_dot4(q0, kv));
    const int d1 = simd_sum(sparse_i8_dot4(q1, kv));
    const int d2 = simd_sum(sparse_i8_dot4(q2, kv));
    const int d3 = simd_sum(sparse_i8_dot4(q3, kv));
    if (!lane)
      scores[ulong(group.y) * p.score_stride + pos] = sparse_i8_score(d0, d1, d2, d3, w, float(key_scales[slot]));
  }
}

// LayerNorm of a query's input or a key. Each thread owns every 128th value.
kernel void sparse_layer_norm(device const bfloat *input [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                              device const bfloat *bias [[buffer(2)]], device bfloat *output [[buffer(3)]],
                              constant uint &width [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[4];
  float mean = 0;
  for (uint pass = 0; pass < 2; ++pass) {
    float local = 0;
    for (uint i = tid; i < width; i += 128) {
      const float x = float(input[row * width + i]) - mean;
      local += pass ? x * x : x;
    }
    const float sum = simd_sum(local);
    if (!lane) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float average = (partial[0] + partial[1] + partial[2] + partial[3]) / width;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!pass) mean = average;
    else {
      const float scale = rsqrt(average + 1e-6f);
      for (uint i = tid; i < width; i += 128) {
        const float x = float(input[row * width + i]) - mean;
        output[row * width + i] = bfloat(x * scale * float(weight[i]) + float(bias[i]));
      }
    }
  }
}

// All 16 MQA query heads of one row share a threadgroup (4 simdgroups, 128
// threads). Reading Q directly from device memory (L1-resident, 8 KiB/row) and
// staging K/V in two 128-dim halves keeps threadgroup memory to 10.3 KiB so 3
// threadgroups run concurrently per core to hide scattered KV gather latency.
struct SparseMqaTile {
  alignas(16) bfloat kv[32 * 128];
  union {
    alignas(16) float scores[SPARSE_QUERY_HEADS * 32];
    alignas(16) bfloat probs[SPARSE_QUERY_HEADS * 32];
  };
  uint slots[32];
  float row_max[SPARSE_QUERY_HEADS];
  float row_sum[SPARSE_QUERY_HEADS];
  float row_scale[SPARSE_QUERY_HEADS];
};

template<bool Fp8Kv>
__attribute__((always_inline)) inline void
sparse_mqa_gather_kv_half(threadgroup SparseMqaTile &tile, device const uchar *src, device const uchar *src_scales,
                          uint block_keys, uint half_d, uint tid) {
  if constexpr (Fp8Kv) {
    // 32 rows x 8 uint4s (128 FP8 bytes each) = 256 loads = 2 per thread.
    for (uint i = tid; i < 32 * 8; i += 128) {
      const uint k_idx = i >> 3;
      const uint vec = i & 7u;
      threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(tile.kv) + i * 4;
      if (k_idx < block_keys) {
        const uint slot = tile.slots[k_idx];
        const uint4 packed = reinterpret_cast<device const uint4 *>(
            src + ulong(slot) * SPARSE_MQA_WIDTH + half_d * 128u)[vec];
        const uint s_exp = uint(src_scales[ulong(slot) * 2u + half_d]);
        dst[0] = decode_fp8_e4m3_bf16_4(packed.x, s_exp);
        dst[1] = decode_fp8_e4m3_bf16_4(packed.y, s_exp);
        dst[2] = decode_fp8_e4m3_bf16_4(packed.z, s_exp);
        dst[3] = decode_fp8_e4m3_bf16_4(packed.w, s_exp);
      } else {
        dst[0] = bfloat4(bfloat(0.0f));
        dst[1] = bfloat4(bfloat(0.0f));
        dst[2] = bfloat4(bfloat(0.0f));
        dst[3] = bfloat4(bfloat(0.0f));
      }
    }
  } else {
    device const bfloat *bf = reinterpret_cast<device const bfloat *>(src);
    for (uint i = tid; i < 32 * 16; i += 128) {
      const uint k_idx = i >> 4;
      const uint chunk = i & 15u;
      reinterpret_cast<threadgroup uint4 *>(tile.kv)[i] =
          k_idx < block_keys
              ? reinterpret_cast<device const uint4 *>(
                    bf + ulong(tile.slots[k_idx]) * SPARSE_MQA_WIDTH + half_d * 128u)[chunk]
              : uint4(0);
    }
  }
}

__attribute__((always_inline)) inline float
sparse_mqa_softmax_head(threadgroup SparseMqaTile &tile, uint h, uint block_keys, uint lane) {
  const float s = lane < block_keys ? tile.scores[h * 32 + lane] : -INFINITY;
  const float bmax = simd_max(s);
  const float old_max = tile.row_max[h];
  const float new_max = max(old_max, bmax);
  const float prev_scale = old_max == -INFINITY ? 0.0f : exp(old_max - new_max);
  const float prob = lane < block_keys ? exp(s - new_max) : 0.0f;
  const float bsum = simd_sum(prob);
  if (!lane) {
    tile.row_scale[h] = prev_scale;
    tile.row_sum[h] = tile.row_sum[h] * prev_scale + bsum;
    tile.row_max[h] = new_max;
  }
  return prob;
}

template<bool Split, bool Fp8Kv>
inline void sparse_mqa_core(device bfloat *query, device const uchar *keys, device const uchar *key_scales,
                            device const uchar *values, device const uchar *value_scales,
                            device const uint *positions, device bfloat *output, device float *partials,
                            device float2 *meta, device const uint *pages, uint end, uint splits_arg, uint slot_bias,
                            uint2 group, uint tid, uint lane, uint sg, threadgroup SparseMqaTile &tile) {
  const uint split = Split ? group.x : 0u;
  const uint splits = Split ? splits_arg : 1u;
  const uint row = group.y;
  const uint total_keys = min(end, SPARSE_KEYS);
  const uint per_split = max(SPARSE_MQA_SPLIT_KEYS, ((total_keys + splits - 1) / splits + 31u) & ~31u);
  const uint j_start = min(split * per_split, total_keys);
  const uint j_end = min(j_start + per_split, total_keys);

  if (j_start >= j_end) {
    if constexpr (Split) {
      if (tid < SPARSE_QUERY_HEADS)
        meta[(ulong(row) * splits + split) * SPARSE_QUERY_HEADS + tid] = float2(-INFINITY, 0.0f);
    }
    return;
  }

  if (tid < SPARSE_QUERY_HEADS) {
    tile.row_max[tid] = -INFINITY;
    tile.row_sum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qk_desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
  auto q_tensor = tensor(query + ulong(row) * SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH,
                         dextents<int, 2>{256, 16}, array<int, 2>{1, 256});
  auto kv_tensor = tensor(tile.kv, dextents<int, 2>{128, 32}, array<int, 2>{1, 128});
  auto q0 = q_tensor.template slice<64, 16>(0, 0);
  auto k0 = kv_tensor.template slice<64, 32>(0, 0);

  constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<4>> pv_op;
  auto p_tensor = tensor(tile.probs, dextents<int, 2>{32, 16}, array<int, 2>{1, 32}).template slice<32, 16>(0, 0);
  auto v_tensor = kv_tensor.template slice<128, 32>(0, 0);
  auto o_acc0 = pv_op.template get_destination_cooperative_tensor<decltype(p_tensor), decltype(v_tensor), float>();
  auto o_acc1 = pv_op.template get_destination_cooperative_tensor<decltype(p_tensor), decltype(v_tensor), float>();
#pragma unroll
  for (ushort i = 0; i < o_acc0.get_capacity(); ++i) {
    o_acc0[i] = 0.0f;
    o_acc1[i] = 0.0f;
  }

  device const uint *row_pos = positions + ulong(row) * SPARSE_KEYS;
  for (uint j = j_start; j < j_end; j += 32) {
    const uint block_keys = min(32u, j_end - j);
    if (tid < 32) {
      const uint pos = tid < block_keys ? (end <= SPARSE_KEYS ? (j + tid) : row_pos[j + tid]) : 0u;
      tile.slots[tid] = tid < block_keys ? sparse_address(pages, pos + slot_bias) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto qk_acc = qk_op.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
#pragma unroll
    for (ushort i = 0; i < qk_acc.get_capacity(); ++i) qk_acc[i] = 0.0f;

    for (uint half_d = 0; half_d < 2; ++half_d) {
      sparse_mqa_gather_kv_half<Fp8Kv>(tile, keys, key_scales, block_keys, half_d, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto q_s0 = q_tensor.template slice<64, 16>(int(half_d * 128u), 0);
      auto k_s0 = kv_tensor.template slice<64, 32>(0, 0);
      qk_op.run(q_s0, k_s0, qk_acc);
      auto q_s1 = q_tensor.template slice<64, 16>(int(half_d * 128u + 64u), 0);
      auto k_s1 = kv_tensor.template slice<64, 32>(64, 0);
      qk_op.run(q_s1, k_s1, qk_acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (ushort i = 0; i < qk_acc.get_capacity(); ++i) {
      if (!qk_acc.is_valid_element(i)) continue;
      const auto idx = qk_acc.get_multidimensional_index(i);
      tile.scores[idx[1] * 32 + idx[0]] = qk_acc[i] * (1.0f / 16.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Keep probabilities in named scalars rather than a thread-local array
    // across the barrier separating tile.scores reads from tile.probs writes.
    const uint h0 = sg * 4u;
    const float p0 = sparse_mqa_softmax_head(tile, h0 + 0u, block_keys, lane);
    const float p1 = sparse_mqa_softmax_head(tile, h0 + 1u, block_keys, lane);
    const float p2 = sparse_mqa_softmax_head(tile, h0 + 2u, block_keys, lane);
    const float p3 = sparse_mqa_softmax_head(tile, h0 + 3u, block_keys, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tile.probs[(h0 + 0u) * 32u + lane] = bfloat(p0);
    tile.probs[(h0 + 1u) * 32u + lane] = bfloat(p1);
    tile.probs[(h0 + 2u) * 32u + lane] = bfloat(p2);
    tile.probs[(h0 + 3u) * 32u + lane] = bfloat(p3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (ushort i = 0; i < o_acc0.get_capacity(); ++i) {
      if (!o_acc0.is_valid_element(i)) continue;
      const auto idx = o_acc0.get_multidimensional_index(i);
      const float sc = tile.row_scale[idx[1]];
      o_acc0[i] *= sc;
      o_acc1[i] *= sc;
    }
    sparse_mqa_gather_kv_half<Fp8Kv>(tile, values, value_scales, block_keys, 0, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pv_op.run(p_tensor, v_tensor, o_acc0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sparse_mqa_gather_kv_half<Fp8Kv>(tile, values, value_scales, block_keys, 1, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pv_op.run(p_tensor, v_tensor, o_acc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (Split) {
    const ulong slot_base = ulong(row) * splits + split;
    if (tid < SPARSE_QUERY_HEADS)
      meta[slot_base * SPARSE_QUERY_HEADS + tid] = float2(tile.row_max[tid], tile.row_sum[tid]);
    device float *dst = partials + slot_base * SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
#pragma unroll
    for (ushort i = 0; i < o_acc0.get_capacity(); ++i) {
      if (!o_acc0.is_valid_element(i)) continue;
      const auto idx = o_acc0.get_multidimensional_index(i);
      dst[idx[1] * SPARSE_MQA_WIDTH + idx[0]] = o_acc0[i];
      dst[idx[1] * SPARSE_MQA_WIDTH + 128u + idx[0]] = o_acc1[i];
    }
  } else {
    device bfloat *dst = output + ulong(row) * SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
#pragma unroll
    for (ushort i = 0; i < o_acc0.get_capacity(); ++i) {
      if (!o_acc0.is_valid_element(i)) continue;
      const auto idx = o_acc0.get_multidimensional_index(i);
      const float inv = 1.0f / tile.row_sum[idx[1]];
      dst[idx[1] * SPARSE_MQA_WIDTH + idx[0]] = bfloat(o_acc0[i] * inv);
      dst[idx[1] * SPARSE_MQA_WIDTH + 128u + idx[0]] = bfloat(o_acc1[i] * inv);
    }
  }
}

kernel void sparse_mqa_bf16(device bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                            device const uchar *values [[buffer(2)]], device const uint *positions [[buffer(3)]],
                            device bfloat *output [[buffer(4)]], device const uint *pages [[buffer(5)]],
                            constant SparseRows &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseMqaTile tile;
  sparse_mqa_core<false, false>(query, keys, nullptr, values, nullptr, positions, output, nullptr, nullptr, pages,
                                p.first_position + group.y + 1u, 1u, p.slot_bias, group, tid, lane, sg, tile);
}

kernel void sparse_mqa_fp8(device bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                           device const uchar *key_scales [[buffer(2)]], device const uchar *values [[buffer(3)]],
                           device const uchar *value_scales [[buffer(4)]], device const uint *positions [[buffer(5)]],
                           device bfloat *output [[buffer(6)]], device const uint *pages [[buffer(7)]],
                           constant SparseRows &p [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseMqaTile tile;
  sparse_mqa_core<false, true>(query, keys, key_scales, values, value_scales, positions, output, nullptr, nullptr,
                               pages, p.first_position + group.y + 1u, 1u, p.slot_bias, group, tid, lane, sg, tile);
}

kernel void sparse_mqa_split_bf16(device bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                  device const uchar *values [[buffer(2)]], device const uint *positions [[buffer(3)]],
                                  device float *partials [[buffer(4)]], device float2 *meta [[buffer(5)]],
                                  device const uint *pages [[buffer(6)]], constant SparseRows &p [[buffer(7)]],
                                  uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseMqaTile tile;
  sparse_mqa_core<true, false>(query, keys, nullptr, values, nullptr, positions, nullptr, partials, meta, pages,
                               p.first_position + group.y + 1u, p.splits, p.slot_bias, group, tid, lane, sg, tile);
}

kernel void sparse_mqa_split_fp8(device bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                 device const uchar *key_scales [[buffer(2)]], device const uchar *values [[buffer(3)]],
                                 device const uchar *value_scales [[buffer(4)]],
                                 device const uint *positions [[buffer(5)]], device float *partials [[buffer(6)]],
                                 device float2 *meta [[buffer(7)]], device const uint *pages [[buffer(8)]],
                                 constant SparseRows &p [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseMqaTile tile;
  sparse_mqa_core<true, true>(query, keys, key_scales, values, value_scales, positions, nullptr, partials, meta, pages,
                              p.first_position + group.y + 1u, p.splits, p.slot_bias, group, tid, lane, sg, tile);
}

// Batched multi-lane MQA kernels: all active lanes' rows run in 1 dispatch
// with per-row causal length and per-lane page table via address table.
kernel void sparse_mqa_bf16_batch(device bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                  device const uchar *values [[buffer(2)]], device const uint *positions [[buffer(3)]],
                                  device bfloat *output [[buffer(4)]], constant SparseBatchRows &p [[buffer(5)]],
                                  constant ulong *page_tables [[buffer(6)]],
                                  uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseMqaTile tile;
  const SparseRowMeta rm = p.row[group.y];
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  sparse_mqa_core<false, false>(query, keys, nullptr, values, nullptr, positions, output, nullptr, nullptr, pages,
                                rm.position + 1u, 1u, p.slot_bias, group, tid, lane, sg, tile);
}

kernel void sparse_mqa_fp8_batch(device bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                 device const uchar *key_scales [[buffer(2)]], device const uchar *values [[buffer(3)]],
                                 device const uchar *value_scales [[buffer(4)]],
                                 device const uint *positions [[buffer(5)]], device bfloat *output [[buffer(6)]],
                                 constant SparseBatchRows &p [[buffer(7)]], constant ulong *page_tables [[buffer(8)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseMqaTile tile;
  const SparseRowMeta rm = p.row[group.y];
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  sparse_mqa_core<false, true>(query, keys, key_scales, values, value_scales, positions, output, nullptr, nullptr,
                               pages, rm.position + 1u, 1u, p.slot_bias, group, tid, lane, sg, tile);
}

kernel void sparse_mqa_split_bf16_batch(device bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                        device const uchar *values [[buffer(2)]],
                                        device const uint *positions [[buffer(3)]],
                                        device float *partials [[buffer(4)]], device float2 *meta [[buffer(5)]],
                                        constant SparseBatchRows &p [[buffer(6)]],
                                        constant ulong *page_tables [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseMqaTile tile;
  const SparseRowMeta rm = p.row[group.y];
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  sparse_mqa_core<true, false>(query, keys, nullptr, values, nullptr, positions, nullptr, partials, meta, pages,
                               rm.position + 1u, p.splits, p.slot_bias, group, tid, lane, sg, tile);
}

kernel void sparse_mqa_split_fp8_batch(device bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                       device const uchar *key_scales [[buffer(2)]],
                                       device const uchar *values [[buffer(3)]],
                                       device const uchar *value_scales [[buffer(4)]],
                                       device const uint *positions [[buffer(5)]],
                                       device float *partials [[buffer(6)]], device float2 *meta [[buffer(7)]],
                                       constant SparseBatchRows &p [[buffer(8)]],
                                       constant ulong *page_tables [[buffer(9)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SparseMqaTile tile;
  const SparseRowMeta rm = p.row[group.y];
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  sparse_mqa_core<true, true>(query, keys, key_scales, values, value_scales, positions, nullptr, partials, meta, pages,
                              rm.position + 1u, p.splits, p.slot_bias, group, tid, lane, sg, tile);
}

kernel void sparse_mqa_reduce(device const float *partials [[buffer(0)]], device const float2 *meta [[buffer(1)]],
                              device bfloat *output [[buffer(2)]], constant SparseRows &p [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint head = group.x, row = group.y;
  const uint splits = p.splits;
  float max_val = -INFINITY;
  for (uint s = 0; s < splits; ++s) {
    const float2 m = meta[(ulong(row) * splits + s) * SPARSE_QUERY_HEADS + head];
    if (m.y > 0.0f) max_val = max(max_val, m.x);
  }
  float sum = 0.0f;
  float acc = 0.0f;
  for (uint s = 0; s < splits; ++s) {
    const ulong base = ulong(row) * splits + s;
    const float2 m = meta[base * SPARSE_QUERY_HEADS + head];
    if (m.y > 0.0f) {
      const float scale = exp(m.x - max_val);
      sum += m.y * scale;
      acc += partials[(base * SPARSE_QUERY_HEADS + head) * SPARSE_MQA_WIDTH + tid] * scale;
    }
  }
  output[(ulong(row) * SPARSE_QUERY_HEADS + head) * SPARSE_MQA_WIDTH + tid] = bfloat(acc * (1.0f / sum));
}

// The predictor keeps unquantized keys and values. Its index is still FP8.
kernel void sparse_store(device const bfloat *x [[buffer(0)]], device bfloat *cache [[buffer(1)]],
                         device const uint *pages [[buffer(2)]], constant SparseRows &p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  const uint dest = sparse_address(pages, p.first_position + i / p.score_stride + p.slot_bias);
  cache[dest * p.score_stride + i % p.score_stride] = x[i];
}

kernel void sparse_store_batch(device const bfloat *x [[buffer(0)]], device bfloat *cache [[buffer(1)]],
                               constant SparseBatchRows &p [[buffer(2)]], constant ulong *page_tables [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
  const uint row = i / p.score_stride;
  const uint col = i % p.score_stride;
  const SparseRowMeta rm = p.row[row];
  device const uint *pages = reinterpret_cast<device const uint *>(page_tables[rm.page_table]);
  const uint dest = sparse_address(pages, rm.position + p.slot_bias);
  cache[ulong(dest) * p.score_stride + col] = x[i];
}
