#include "metal/abi/DcBox.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_nvfp4.h"

#include <metal_stdlib>

using namespace metal;

// Exact IEEE-754 outward-rounded int8 [lo, hi] + float32 scale bounding box writer.
template <uint HeadDim, typename Box>
inline void dc_box_store(float lo, float hi, device Box *dst, threadgroup float *scratch,
                         uint tid, uint lane, uint sg) {
  const float local_amax = simd_max(max(fabs(lo), fabs(hi)));
  if (lane == 0u) scratch[sg] = local_amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f;
  for (uint g = 0u; g < HeadDim / 32u; ++g) amax = max(amax, scratch[g]);
  float scale = max(amax / 127.0f, 1e-30f);
  if (127.0f * scale < amax) scale = as_type<float>(as_type<uint>(scale) + 1u);
  int qlo = clamp(int(floor(lo / scale)), -127, 127);
  int qhi = clamp(int(ceil(hi / scale)), -127, 127);
  if (float(qlo) * scale > lo && qlo > -127) --qlo;
  if (float(qhi) * scale < hi && qhi < 127) ++qhi;
  dst->lo[tid] = int8_t(qlo);
  dst->hi[tid] = int8_t(qhi);
  if (tid == 0u) {
    dst->scale = scale;
    dst->pad[0] = 0u;
    dst->pad[1] = 0u;
    dst->pad[2] = 0u;
  }
}

template <uint HeadDim, bool InBlocks, typename Box>
inline void dc_box_build_q8_body(device const SplashKvPage *page_table, device Box *boxes,
                                 constant DcBoxBuildParams &p, threadgroup float *scratch, uint2 group, uint tid,
                                 uint lane, uint sg) {
  if (group.x >= p.page_count || group.y >= p.kv_heads) return;
  const uint logical_page = p.first_page + group.x;
  const uint head = group.y;
  const SplashKvPage entry = page_table[logical_page];
  const uint index = p.kv.extent_pages == 1u ? 0u : splash_kv_page_index(entry);
  device uchar *region = splash_kv_extent(entry, index) + p.kv.offset;
  const uint data_bytes = p.kv_heads * DC_BOX_PAGE_TOKENS * HeadDim;
  const uint scale_bytes = p.kv_heads * DC_BOX_PAGE_TOKENS * uint(sizeof(float));
  const ulong key_scales_off =
      splash_kv_offset(p.kv.extent_pages, data_bytes, scale_bytes, 0u, SPLASH_KV_KEY_SCALES, 0u);
  const ulong tokens = ulong(p.kv_heads) * DC_BOX_PAGE_TOKENS;
  device const int8_t *keys = reinterpret_cast<device const int8_t *>(region) + ulong(index) * tokens * HeadDim;
  device const float *scales =
      reinterpret_cast<device const float *>(region + key_scales_off) + ulong(index) * tokens;
  float lo = INFINITY, hi = -INFINITY;
  for (uint t = 0u; t < DC_BOX_PAGE_TOKENS; ++t) {
    const ulong el = InBlocks ? splash_kv_block_element(head, t, tid, HeadDim)
                              : splash_kv_key_element(head, t, tid, HeadDim);
    const float v = float(keys[el]) * scales[splash_kv_scale_element(head, t)];
    lo = min(lo, v);
    hi = max(hi, v);
  }
  dc_box_store<HeadDim>(lo, hi, boxes + ulong(logical_page) * p.box_stride + head, scratch, tid, lane, sg);
}

template <uint HeadDim, typename Box>
inline void dc_box_build_bf16_body(device const SplashKvPage *page_table, device Box *boxes,
                                   constant DcBoxBuildParams &p, threadgroup float *scratch, uint2 group, uint tid,
                                   uint lane, uint sg) {
  if (group.x >= p.page_count || group.y >= p.kv_heads) return;
  const uint logical_page = p.first_page + group.x;
  const uint head = group.y;
  const SplashKvPage entry = page_table[logical_page];
  const uint index = p.kv.extent_pages == 1u ? 0u : splash_kv_page_index(entry);
  device uchar *region = splash_kv_extent(entry, index) + p.kv.offset;
  const ulong tokens = ulong(p.kv_heads) * DC_BOX_PAGE_TOKENS;
  device const bfloat *keys = reinterpret_cast<device const bfloat *>(region) + ulong(index) * tokens * HeadDim;
  float lo = INFINITY, hi = -INFINITY;
  for (uint t = 0u; t < DC_BOX_PAGE_TOKENS; ++t) {
    const float v = float(keys[splash_kv_key_element(head, t, tid, HeadDim)]);
    lo = min(lo, v);
    hi = max(hi, v);
  }
  dc_box_store<HeadDim>(lo, hi, boxes + ulong(logical_page) * p.box_stride + head, scratch, tid, lane, sg);
}

#define DC_BOX_BUILD_KERNEL(Name, Body, HeadDim, Box)                                                           \
  kernel void Name(device const SplashKvPage *page_table [[buffer(0)]], device Box *boxes [[buffer(1)]],        \
                   constant DcBoxBuildParams &p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],    \
                   uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],           \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                                \
    threadgroup float scratch[(HeadDim) / 32u];                                                                 \
    Body(page_table, boxes, p, scratch, group, tid, lane, sg);                                                  \
  }

DC_BOX_BUILD_KERNEL(dc_box_build_q8_128, (dc_box_build_q8_body<128u, false, DcBox128>), 128u, DcBox128)
DC_BOX_BUILD_KERNEL(dc_box_build_q8_256, (dc_box_build_q8_body<256u, false, DcBox256>), 256u, DcBox256)
DC_BOX_BUILD_KERNEL(dc_box_build_q8_blocks_128, (dc_box_build_q8_body<128u, true, DcBox128>), 128u, DcBox128)
DC_BOX_BUILD_KERNEL(dc_box_build_q8_blocks_256, (dc_box_build_q8_body<256u, true, DcBox256>), 256u, DcBox256)
DC_BOX_BUILD_KERNEL(dc_box_build_bf16_128, (dc_box_build_bf16_body<128u, DcBox128>), 128u, DcBox128)
DC_BOX_BUILD_KERNEL(dc_box_build_bf16_256, (dc_box_build_bf16_body<256u, DcBox256>), 256u, DcBox256)
#undef DC_BOX_BUILD_KERNEL

kernel void dc_box_build_nvfp4_256(device const SplashKvPage *page_table [[buffer(0)]],
                                   device DcBox256 *boxes [[buffer(1)]],
                                   constant DcBoxBuildParams &p [[buffer(2)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint HeadDim = 256u;
  constexpr uint TokenData = HeadDim / 2u;   // 128 bytes
  constexpr uint TokenScale = HeadDim / 16u; // 16 bytes
  threadgroup float scratch[HeadDim / 32u];
  if (group.x >= p.page_count || group.y >= p.kv_heads) return;
  const uint logical_page = p.first_page + group.x;
  const uint head = group.y;
  const SplashKvPage entry = page_table[logical_page];
  const uint index = p.kv.extent_pages == 1u ? 0u : splash_kv_page_index(entry);
  device uchar *region = splash_kv_extent(entry, index) + p.kv.offset;
  const uint data_bytes = p.kv_heads * DC_BOX_PAGE_TOKENS * TokenData;
  const uint scale_bytes = p.kv_heads * DC_BOX_PAGE_TOKENS * TokenScale;
  const ulong key_scales_off =
      splash_kv_offset(p.kv.extent_pages, data_bytes, scale_bytes, 0u, SPLASH_KV_KEY_SCALES, 0u);
  device const uchar *keys = region + ulong(index) * data_bytes + ulong(head) * DC_BOX_PAGE_TOKENS * TokenData;
  device const uchar *scales =
      region + key_scales_off + ulong(index) * scale_bytes + ulong(head) * DC_BOX_PAGE_TOKENS * TokenScale;
  const uint byte_in_token = tid >> 1;
  const bool high_nibble = (tid & 1u) != 0u;
  const uint block_in_token = tid >> 4;
  float lo = INFINITY, hi = -INFINITY;
  for (uint t = 0u; t < DC_BOX_PAGE_TOKENS; ++t) {
    const uint code_byte = keys[ulong(t) * TokenData + byte_in_token];
    const uint scale_byte = scales[ulong(t) * TokenScale + block_in_token];
    const float scaled = splash_nvfp4_scaled_of(scale_byte);
    const uint nan = uint(splash_nvfp4_nan_bits(scale_byte));
    const uint word = splash_nvfp4_pair_word(code_byte, scaled, nan | (nan << 16));
    const ushort bits = ushort(high_nibble ? (word >> 16) : (word & 0xFFFFu));
    const float v = float(as_type<bfloat>(bits));
    lo = min(lo, v);
    hi = max(hi, v);
  }
  dc_box_store<HeadDim>(lo, hi, boxes + ulong(logical_page) * p.box_stride + head, scratch, tid, lane, sg);
}

template <uint HeadDim, typename Box>
inline void dc_box_score_body(device const bfloat *queries, device const Box *boxes, device float *ub_scores,
                              device float *mid_scores, constant DcBoxScoreParams &p, uint2 group, uint2 groups,
                              uint lane, uint sg) {
  constexpr uint kSimdgroups = 8u;
  constexpr uint kChunks = HeadDim / 4u;
  constexpr uint kPerLane = kChunks / 32u; // 1 for D=128, 2 for D=256
  const uint row = group.y;
  if (row >= p.rows) return;
  const float c_d = float(HeadDim + 4u) * (1.0f / 4194304.0f); // (D + 4) * 2^-22
  const uint total_q = p.kv_heads * p.query_group;
  device const bfloat4 *q_row =
      reinterpret_cast<device const bfloat4 *>(queries + ulong(row) * total_q * HeadDim);
  const uint stride = groups.x * kSimdgroups;
  for (uint page = group.x * kSimdgroups + sg; page < p.pages; page += stride) {
    float max_ub = -INFINITY;
    float max_mid = -INFINITY;
    for (uint h = 0u; h < p.kv_heads; ++h) {
      device const Box &box = boxes[ulong(page) * p.box_stride + h];
      const float scale = box.scale;
      float4 lo4[kPerLane], hi4[kPerLane], mid4[kPerLane];
      float k_sq = 0.0f;
      for (uint c = 0u; c < kPerLane; ++c) {
        const uint off = c * 32u + lane;
        lo4[c] = float4(reinterpret_cast<device const char4 *>(box.lo)[off]);
        hi4[c] = float4(reinterpret_cast<device const char4 *>(box.hi)[off]);
        mid4[c] = 0.5f * (lo4[c] + hi4[c]);
        const float4 abs4 = max(fabs(lo4[c]), fabs(hi4[c]));
        k_sq += dot(abs4, abs4);
      }
      const float k_l2 = sqrt(simd_sum(k_sq)) * scale;
      for (uint g = 0u; g < p.query_group; ++g) {
        device const bfloat4 *qh = q_row + ulong(h * p.query_group + g) * kChunks;
        float q_sq = 0.0f, ub_part = 0.0f, mid_part = 0.0f;
        for (uint c = 0u; c < kPerLane; ++c) {
          const float4 qv = float4(qh[c * 32u + lane]);
          q_sq += dot(qv, qv);
          ub_part += dot(max(qv, 0.0f), hi4[c]) + dot(min(qv, 0.0f), lo4[c]);
          mid_part += dot(qv, mid4[c]);
        }
        const float q_l2 = sqrt(simd_sum(q_sq));
        const float ub = simd_sum(ub_part) * scale + c_d * q_l2 * k_l2;
        const float mid = simd_sum(mid_part) * scale;
        max_ub = max(max_ub, ub);
        max_mid = max(max_mid, mid);
      }
    }
    if (lane == 0u) {
      ub_scores[ulong(row) * p.score_stride + page] = max_ub;
      mid_scores[ulong(row) * p.score_stride + page] = max_mid;
    }
  }
}

kernel void dc_box_score_128(device const bfloat *queries [[buffer(0)]], device const DcBox128 *boxes [[buffer(1)]],
                             device float *ub_scores [[buffer(2)]], device float *mid_scores [[buffer(3)]],
                             constant DcBoxScoreParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                             uint2 groups [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  dc_box_score_body<128u>(queries, boxes, ub_scores, mid_scores, p, group, groups, lane, sg);
}

kernel void dc_box_score_256(device const bfloat *queries [[buffer(0)]], device const DcBox256 *boxes [[buffer(1)]],
                             device float *ub_scores [[buffer(2)]], device float *mid_scores [[buffer(3)]],
                             constant DcBoxScoreParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                             uint2 groups [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  dc_box_score_body<256u>(queries, boxes, ub_scores, mid_scores, p, group, groups, lane, sg);
}

inline uint dc_box_sort_key(float x) {
  const uint u = as_type<uint>(x);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct DcBoxSelectScratch {
  atomic_uint histogram[1024u];
  uint simd_counts[DC_BOX_SELECT_THREADS / 32u];
  uint threshold_bin;
  uint threshold_wanted;
  uint threshold_all;
};
static_assert(sizeof(DcBoxSelectScratch) <= 32768u, "DC-Box select scratch fits threadgroup memory");

inline void dc_box_mark_top(device const float *s, uint n, uint k, device atomic_uint *atomic_bits,
                            threadgroup DcBoxSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kThreads = DC_BOX_SELECT_THREADS;
  constexpr uint kBits = 10u, kBins = 1u << kBits;
  constexpr uint kRun = kBins / kThreads;
  if (!k || !n) return;
  if (k >= n) {
    for (uint p = tid; p < n; p += kThreads)
      atomic_fetch_or_explicit(&atomic_bits[p / 4u], 0xFFu << ((p % 4u) * 8u), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    return;
  }
  uint prefix = 0u, prefix_mask = 0u, wanted = k;
  bool all = false;
  for (int high = 31; high >= 0 && !all; high -= int(kBits)) {
    const uint width = min(kBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < bins; i += kThreads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += kThreads) {
      const uint v = dc_box_sort_key(s[i]);
      if ((v & prefix_mask) == prefix)
        atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint run[kRun], local = 0u;
    for (uint j = 0u; j < kRun; ++j) {
      const uint below = tid * kRun + j;
      run[j] = below < bins ? atomic_load_explicit(&x.histogram[bins - 1u - below], memory_order_relaxed) : 0u;
      local += run[j];
    }
    const uint inclusive = simd_prefix_inclusive_sum(local);
    if (lane == 31u) x.simd_counts[sg] = inclusive;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_sg = lane < (kThreads / 32u) ? x.simd_counts[lane] : 0u;
    const uint sg_off = simd_shuffle(simd_prefix_exclusive_sum(n_sg), ushort(sg));
    uint above = inclusive - local + sg_off;
    if (above < wanted && above + local >= wanted)
      for (uint j = 0u; j < kRun; ++j) {
        if (above + run[j] >= wanted) {
          x.threshold_bin = bins - 1u - (tid * kRun + j);
          x.threshold_wanted = wanted - above;
          x.threshold_all = run[j] == wanted - above ? 1u : 0u;
          break;
        }
        above += run[j];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= x.threshold_bin << shift;
    prefix_mask |= (bins - 1u) << shift;
    wanted = x.threshold_wanted;
    all = x.threshold_all != 0u;
  }
  if (tid == 0u) {
    uint taken_eq = 0u;
    for (uint p = 0u; p < n; ++p) {
      const uint v = dc_box_sort_key(s[p]) & prefix_mask;
      if (v > prefix || (v == prefix && (all || taken_eq++ < wanted)))
        atomic_fetch_or_explicit(&atomic_bits[p / 4u], 0xFFu << ((p % 4u) * 8u), memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
}

// Marks top UB, top midpoint, sink, and local pages as 8-block bytes in the block bitmap.
kernel void dc_box_select(device const float *ub_scores [[buffer(0)]],
                          device const float *mid_scores [[buffer(1)]],
                          device uint *mask [[buffer(2)]],
                          constant DcBoxSelectParams &p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup DcBoxSelectScratch x;
  if (row >= p.rows) return;
  device uint *bits = mask + ulong(row) * p.mask_words;
  for (uint w = tid; w < p.mask_words; w += DC_BOX_SELECT_THREADS) bits[w] = 0u;
  threadgroup_barrier(mem_flags::mem_device);
  device atomic_uint *atomic_bits = reinterpret_cast<device atomic_uint *>(bits);
  dc_box_mark_top(ub_scores + ulong(row) * p.score_stride, p.pages, min(p.top_ub_pages, p.pages), atomic_bits, x, tid,
                  lane, sg);
  dc_box_mark_top(mid_scores + ulong(row) * p.score_stride, p.pages, min(p.top_mid_pages, p.pages), atomic_bits, x,
                  tid, lane, sg);
  const uint sink_end = min(p.sink_pages, p.pages);
  for (uint s = tid; s < sink_end; s += DC_BOX_SELECT_THREADS)
    atomic_fetch_or_explicit(&atomic_bits[s / 4u], 0xFFu << ((s % 4u) * 8u), memory_order_relaxed);
  const uint local_start = p.pages > p.local_pages ? p.pages - p.local_pages : 0u;
  for (uint l = local_start + tid; l < p.pages; l += DC_BOX_SELECT_THREADS)
    atomic_fetch_or_explicit(&atomic_bits[l / 4u], 0xFFu << ((l % 4u) * 8u), memory_order_relaxed);
}
