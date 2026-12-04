#include "metal/abi/LatentAttention.h"
#include "metal/abi/Hy4Forward.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_latent.h"
#include "metal/kernels/common/sgmatrix.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;

// Latent attention (metal/abi/LatentAttention.h), as Hy4's reference
// (dev/tools/hy4_reference.py) computes it: each head's scores
// over the row's keys, scaled; their softmax beside the head's sink logit,
// which takes its share of the denominator and no value; and the sum of the
// keys, each its own value, by those weights. Three passes: the scores of
// every head and key, their softmax in place, and the weighted sums, over
// parts of the keys added by a fourth when a pass splits them.

constant constexpr uint kDim = LATENT_ATTENTION_DIM;
constant constexpr uint kThreads = LATENT_ATTENTION_THREADS;
constant constexpr uint kHeadBlock = LATENT_ATTENTION_HEAD_BLOCK;

// A key's source (Keys) reads its values through key4 from a Key: the
// step's bf16 latents (`plain`) and Hy4's bf16 pages through their address,
// Hy4's latent rows of another format through Hy4LatentKey.
inline bfloat4 key4(device const bfloat *key, uint d) { return *reinterpret_cast<device const bfloat4 *>(key + d); }
inline bool key_live(device const bfloat *key) { return key != nullptr; }
inline device const bfloat *key_offset(device const bfloat *key, uint d) { return key + d; }
#define LATENT_BF16_KEYS                                                                                          \
  using Key = device const bfloat *;                                                                              \
  static Key plain(device const bfloat *key) { return key; }
// Hy4 binds all lanes' page tables or rings in one address table.
struct Hy4CachedKeys {
  LATENT_BF16_KEYS
  static constexpr uint width() { return HY4_KEY_WIDTH; }
  using Source = constant ulong *;
  static device const bfloat *at(Source addresses, constant LatentAttentionParams &p, uint index) {
    const uint lane = (index >> HY4_KEY_LANE_SHIFT) & HY4_KEY_LANE_MASK;
    const uint position = index & HY4_KEY_POSITION_MASK;
    if (index & HY4_KEY_RING)
      return reinterpret_cast<device const bfloat *>(addresses[lane]) + ulong(position) * width();
    const SplashKvPage entry = reinterpret_cast<device const SplashKvPage *>(addresses[lane])[position / SplashKvPageTokens];
    const uint page = splash_kv_page_index(entry);
    return reinterpret_cast<device const bfloat *>(splash_kv_extent(entry, page) + p.kv.offset) +
           splash_kv_key_index<1, HY4_KEY_WIDTH>(page, 0, position % SplashKvPageTokens, 0);
  }
};

// Hy4's pages of a format of one width for keys and values (kv_latent.h):
// a paged key is a latent row, read as bf16 values, a code's level times its
// group's scale; a ring's or the step's stays a bf16 latent. `offset` values
// on from the row's start.
template <typename CacheElement> struct Hy4LatentKey {
  device const uchar *row;
  uint quantized, offset;
};
template <typename CacheElement> inline bfloat4 key4(Hy4LatentKey<CacheElement> key, uint d) {
  d += key.offset;
  if (!key.quantized) return *reinterpret_cast<device const bfloat4 *>(reinterpret_cast<device const bfloat *>(key.row) + d);
  if (d >= HY4_LATENT_WIDTH)
    return *reinterpret_cast<device const bfloat4 *>(splash_kv_latent_rope<CacheElement, HY4_LATENT_WIDTH>(key.row) +
                                                     (d - HY4_LATENT_WIDTH));
  return bfloat4(float4(splash_kv_latent_levels<CacheElement, HY4_LATENT_WIDTH>(key.row, d)) *
                 splash_kv_latent_scale<CacheElement, HY4_LATENT_WIDTH>(key.row, d));
}
template <typename CacheElement> inline bool key_live(Hy4LatentKey<CacheElement> key) { return key.row != nullptr; }
template <typename CacheElement> inline Hy4LatentKey<CacheElement> key_offset(Hy4LatentKey<CacheElement> key, uint d) {
  return {key.row, key.quantized, key.offset + d};
}
template <typename CacheElement> struct Hy4CachedLatentKeys {
  static constexpr uint width() { return HY4_KEY_WIDTH; }
  using Source = constant ulong *;
  using Key = Hy4LatentKey<CacheElement>;
  static Key plain(device const bfloat *key) { return {reinterpret_cast<device const uchar *>(key), 0, 0}; }
  static Key at(Source addresses, constant LatentAttentionParams &p, uint index) {
    const uint lane = (index >> HY4_KEY_LANE_SHIFT) & HY4_KEY_LANE_MASK;
    const uint position = index & HY4_KEY_POSITION_MASK;
    if (index & HY4_KEY_RING) return plain(reinterpret_cast<device const bfloat *>(addresses[lane]) + ulong(position) * width());
    const SplashKvPage entry = reinterpret_cast<device const SplashKvPage *>(addresses[lane])[position / SplashKvPageTokens];
    const uint page = splash_kv_page_index(entry);
    return {splash_kv_extent(entry, page) + p.kv.offset +
                (ulong(page) * SplashKvPageTokens + position % SplashKvPageTokens) *
                    SplashKvLatentRow<CacheElement, HY4_LATENT_WIDTH>::Bytes,
            1, 0};
  }
};

// Key `index` of a row's list: a latent of the step's, or a cached one.
template <class Keys>
inline typename Keys::Key latent_key(device const bfloat *window, typename Keys::Source compressed,
                                     constant LatentAttentionParams &p, uint index) {
  if (!(index & LATENT_ATTENTION_WINDOW_KEY)) return Keys::at(compressed, p, index);
  return Keys::plain(window + ulong(index & ~LATENT_ATTENTION_WINDOW_KEY) * Keys::width());
}

// The scaled scores of a decode step's rows: a threadgroup per row,
// LATENT_ATTENTION_HEAD_KEYS keys (a simdgroup each) and 32 heads (a lane
// each), so a step of few rows spreads its heads and keys over the GPU. Each
// score is a chain of 4-value dot products over the key's width, in order.
template <class Keys>
inline void latent_scores_heads(device const bfloat *q, device const bfloat *window, typename Keys::Source compressed,
                                device const uint *indices, device const uint *counts, device float *scores,
                                constant LatentAttentionParams &p, uint3 group, uint lane, uint sg) {
  const uint row = group.x, k = group.y * LATENT_ATTENTION_HEAD_KEYS + sg, h = group.z * 32 + lane;
  if (row >= p.rows || h >= p.heads || k >= counts[row]) return;
  const auto key = latent_key<Keys>(window, compressed, p, indices[ulong(row) * p.key_stride + k]);
  device const bfloat *head = q + (ulong(row) * p.heads + h) * Keys::width();
  float sum = 0.0f;
  for (uint d = 0; d < Keys::width(); d += 4)
    sum += dot(float4(*reinterpret_cast<device const bfloat4 *>(head + d)), float4(key4(key, d)));
  scores[(ulong(row) * p.heads + h) * p.key_stride + k] = sum * p.scale;
}
kernel void latent_attention_576_scores_heads_cached(device const bfloat *q [[buffer(0)]],
                                                     device const bfloat *window [[buffer(1)]],
                                                     device const uint *indices [[buffer(2)]],
                                                     device const uint *counts [[buffer(3)]],
                                                     device float *scores [[buffer(4)]],
                                                     constant LatentAttentionParams &p [[buffer(5)]],
                                                     constant ulong *cache [[buffer(6)]],
                                                     uint3 group [[threadgroup_position_in_grid]],
                                                     uint lane [[thread_index_in_simdgroup]],
                                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  latent_scores_heads<Hy4CachedKeys>(q, window, cache, indices, counts, scores, p, group, lane, sg);
}

// A head's scores of a row in place by their softmax beside its sink: exp(s -
// peak) over their sum plus exp(sink - peak), peak the largest of them and
// the sink. A simdgroup per row and head.
kernel void latent_attention_softmax(device float *scores [[buffer(0)]],
                                     device const uint *counts [[buffer(1)]],
                                     device const float *sinks [[buffer(2)]],
                                     constant LatentAttentionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x, h = group.y;
  if (row >= p.rows || h >= p.heads) return;
  const uint count = counts[row];
  device float *s = scores + (ulong(row) * p.heads + h) * p.key_stride;
  const float sink = sinks[h];
  float peak = sink;
  for (uint k = lane; k < count; k += 32) peak = max(peak, s[k]);
  peak = simd_max(peak);
  float sum = 0.0f;
  for (uint k = lane; k < count; k += 32) sum += exp(s[k] - peak);
  sum = simd_sum(sum) + exp(sink - peak);
  const float inverse = 1.0f / sum;
  for (uint k = lane; k < count; k += 32) s[k] = exp(s[k] - peak) * inverse;
}

// The same softmax for the matrix passes on the matmul units: its weights
// times LATENT_ATTENTION_MPP_WEIGHT_SCALE, as fp16 in place from the start of
// the head's line of scores (a line of 2 * key_stride halves, key_stride at
// least 32), zero to the next multiple of 32 past the count, which the units
// multiply by the bf16 values. A weight's half overwrites scores at or before
// its own, which the simdgroup has read by then.
kernel void latent_attention_softmax_half(device float *scores [[buffer(0)]],
                                          device const uint *counts [[buffer(1)]],
                                          device const float *sinks [[buffer(2)]],
                                          constant LatentAttentionParams &p [[buffer(3)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x, h = group.y;
  if (row >= p.rows || h >= p.heads) return;
  const uint count = counts[row];
  device float *s = scores + (ulong(row) * p.heads + h) * p.key_stride;
  device half *w = reinterpret_cast<device half *>(s);
  const float sink = sinks[h];
  float peak = sink;
  for (uint k = lane; k < count; k += 32) peak = max(peak, s[k]);
  peak = simd_max(peak);
  float sum = 0.0f;
  for (uint k = lane; k < count; k += 32) sum += exp(s[k] - peak);
  sum = simd_sum(sum) + exp(sink - peak);
  // Scaled by LATENT_ATTENTION_MPP_WEIGHT_SCALE: unscaled, the many small
  // weights of a long row fall below fp16's normal range (2^-14).
  const float inverse = LATENT_ATTENTION_MPP_WEIGHT_SCALE / sum;
  for (uint base = 0; base < count; base += 32) {
    const uint k = base + lane;
    const float weight = k < count ? exp(s[k] - peak) * inverse : 0.0f;
    // Halves base to base + 31 overwrite scores base / 2 to base / 2 + 15,
    // which this and earlier steps read.
    simdgroup_barrier(mem_flags::mem_device);
    w[k] = half(weight);
  }
}

// The same softmax of the matmul units' scores in p.score_splits parts of
// the width (part s at row s * p.rows + row), added in part order: a
// threadgroup of LATENT_ATTENTION_SOFTMAX_THREADS per row and head, each
// thread's keys (k = tid + i * threads) held in registers, so that all loads
// of a head's line are in flight at once and every score is read before any
// weight overwrites it. The largest of them and the sum of their exponentials
// reduce over the threadgroup. Key strides past
// LATENT_ATTENTION_SOFTMAX_KEYS keys take one part (LatentAttention::add).
kernel void latent_attention_softmax_parts(device float *scores [[buffer(0)]],
                                           device const uint *counts [[buffer(1)]],
                                           device const float *sinks [[buffer(2)]],
                                           constant LatentAttentionParams &p [[buffer(3)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint threads = LATENT_ATTENTION_SOFTMAX_THREADS, most = LATENT_ATTENTION_SOFTMAX_KEYS / threads;
  threadgroup float partial[threads / 32];
  const uint row = group.x, h = group.y;
  if (row >= p.rows || h >= p.heads) return;   // uniform per threadgroup
  const uint count = counts[row], line = (count + 31) / 32 * 32;
  const ulong part = ulong(p.rows) * p.heads * p.key_stride;
  device float *s = scores + (ulong(row) * p.heads + h) * p.key_stride;
  device half *w = reinterpret_cast<device half *>(s);
  const float sink = sinks[h];
  float score[most];
  float peak = sink;
#pragma unroll
  for (uint i = 0; i < most; ++i) {
    const uint k = tid + i * threads;
    score[i] = -INFINITY;
    if (k < count) {
      float sum = s[k];
      for (uint split = 1; split < p.score_splits; ++split) sum += s[split * part + k];
      score[i] = sum;
      peak = max(peak, sum);
    }
  }
  peak = simd_max(peak);
  if (lane == 0) partial[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = partial[0];
  for (uint i = 1; i < threads / 32; ++i) peak = max(peak, partial[i]);
  float sum = 0.0f;
#pragma unroll
  for (uint i = 0; i < most; ++i) {
    score[i] = exp(score[i] - peak);   // 0 past the count
    sum += score[i];
  }
  sum = simd_sum(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = exp(sink - peak);
  for (uint i = 0; i < threads / 32; ++i) sum += partial[i];
  // Scaled by LATENT_ATTENTION_MPP_WEIGHT_SCALE as latent_attention_softmax_half's.
  const float inverse = LATENT_ATTENTION_MPP_WEIGHT_SCALE / sum;
#pragma unroll
  for (uint i = 0; i < most; ++i) {
    const uint k = tid + i * threads;
    if (k < line) w[k] = half(score[i] * inverse);
  }
}

// Each head's output of a row: its keys summed by its weights, fp32; with
// p.splits parts, part `split` of it, over that part of the keys, at
// out [rows][splits][heads][LATENT_ATTENTION_DIM]. A threadgroup per row,
// LATENT_ATTENTION_HEAD_BLOCK heads and part; a thread takes four values of
// each of the heads, so each key's value is read once for them.
template <class Keys>
inline void latent_values(device const float *weights, device const bfloat *window, typename Keys::Source compressed,
                          device const uint *indices, device const uint *counts, device float *out,
                          constant LatentAttentionParams &p, uint3 group, uint tid) {
  const uint row = group.x, first = group.y * kHeadBlock, split = group.z, d = tid * 4;
  if (row >= p.rows || first >= p.heads || split >= p.splits || d >= kDim) return;
  const uint heads = min(kHeadBlock, p.heads - first);
  const uint count = counts[row], begin = split * count / p.splits, end = (split + 1) * count / p.splits;
  device const uint *row_indices = indices + ulong(row) * p.key_stride;
  device const float *row_weights = weights + (ulong(row) * p.heads + first) * p.key_stride;
  float4 sums[kHeadBlock];
  for (uint h = 0; h < kHeadBlock; ++h) sums[h] = 0.0f;
  for (uint k = begin; k < end; ++k) {
    const float4 value = float4(key4(latent_key<Keys>(window, compressed, p, row_indices[k]), d));
    for (uint h = 0; h < kHeadBlock; ++h)
      if (h < heads) sums[h] = fma(float4(row_weights[ulong(h) * p.key_stride + k]), value, sums[h]);
  }
  device float *row_out = out + ((ulong(row) * p.splits + split) * p.heads + first) * kDim + d;
  for (uint h = 0; h < heads; ++h) *reinterpret_cast<device float4 *>(row_out + ulong(h) * kDim) = sums[h];
}
kernel void latent_attention_576_values_cached(device const float *weights [[buffer(0)]],
                                    device const bfloat *window [[buffer(1)]],
                                    device const uint *indices [[buffer(2)]], device const uint *counts [[buffer(3)]],
                                    device float *out [[buffer(4)]], constant LatentAttentionParams &p [[buffer(5)]],
                                        constant ulong *cache [[buffer(6)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  latent_values<Hy4CachedKeys>(weights, window, cache, indices, counts, out, p, group, tid);
}

// The matrix passes of a step of many rows (LATENT_ATTENTION_MMA_*), whose
// rows each multiply their 64 heads' queries by their keys and their weights
// by the keys' values in 8x8 simdgroup matrices (common/sgmatrix.h): a
// row's 64 heads are a whole matrix of their own, whose keys no other row
// shares in its order.
constant constexpr uint kMmaKeys = LATENT_ATTENTION_MMA_KEYS;
constant constexpr uint kMmaValues = LATENT_ATTENTION_MMA_VALUES;
constant constexpr uint kMmaHeads = LATENT_ATTENTION_MAX_HEADS;
// The latent values a scores step stages of the queries and the keys.
constant constexpr uint kMmaChunk = 64;
// The keys a values step stages.
constant constexpr uint kMmaValueKeys = 32;
// A pass's threads each stage half a head's and half a key's chunk, or a
// quarter of a key's values; its simdgroups each take 16 heads.
static_assert(LATENT_ATTENTION_MMA_THREADS == 2 * kMmaHeads && LATENT_ATTENTION_MMA_THREADS == 2 * kMmaKeys &&
                  LATENT_ATTENTION_MMA_THREADS == 4 * kMmaValueKeys &&
                  LATENT_ATTENTION_MMA_THREADS / 32 * 16 == kMmaHeads,
              "the matrix passes' staging takes LATENT_ATTENTION_MMA_THREADS threads");

// The scaled scores of LATENT_ATTENTION_MMA_KEYS keys of a row for every
// head, bf16 products summed in fp32: the queries [heads][64] and the keys
// transposed [64][keys] staged a chunk of 64 latent values at a time,
// simdgroup sg the heads 16 sg to 16 sg + 15 against every key of the block.
// Heads past p.heads stage zeros and keys past the row's count zeros, whose
// scores are not written.
template <class Keys>
inline void latent_scores_mma(device const bfloat *q, device const bfloat *window, typename Keys::Source compressed,
                              device const uint *indices, device const uint *counts, device float *scores,
                              constant LatentAttentionParams &p, uint2 group, uint tid,
                              uint lane, uint sg, threadgroup bfloat *queries, threadgroup bfloat *keys) {
  const uint row = group.x, first = group.y * kMmaKeys;
  if (row >= p.rows) return;
  const uint count = counts[row];
  if (first >= count) return;
  device const bfloat *row_q = q + ulong(row) * p.heads * Keys::width();
  // The thread's share of the staging: head tid / 2's 32 values of a chunk,
  // and key tid / 2's.
  const uint stage = tid / 2, part = (tid % 2) * 32;
  device const bfloat *head = stage < p.heads ? row_q + ulong(stage) * Keys::width() : nullptr;
  const typename Keys::Key key =
      first + stage < count
          ? latent_key<Keys>(window, compressed, p, indices[ulong(row) * p.key_stride + first + stage])
          : typename Keys::Key{};
  const sgmatrix::Lane m = sgmatrix::lane_map(lane);
  float2 acc[2][kMmaKeys / 8];
  for (uint a = 0; a < 2; ++a)
    for (uint b = 0; b < kMmaKeys / 8; ++b) acc[a][b] = 0.0f;
  for (uint chunk = 0; chunk < Keys::width(); chunk += kMmaChunk) {
    for (uint i = 0; i < 32; i += 4) {
      *reinterpret_cast<threadgroup bfloat4 *>(queries + stage * kMmaChunk + part + i) =
          head ? *reinterpret_cast<device const bfloat4 *>(head + chunk + part + i) : bfloat4(bfloat(0.0f));
      const bfloat4 v = key_live(key) ? key4(key, chunk + part + i) : bfloat4(bfloat(0.0f));
      for (uint j = 0; j < 4; ++j) keys[(part + i + j) * kMmaKeys + stage] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 0; d < kMmaChunk; d += 8) {
      bfloat2 a[2];
      for (uint i = 0; i < 2; ++i)
        a[i] = *reinterpret_cast<threadgroup const bfloat2 *>(queries + ((sg * 2 + i) * 8 + m.fm) * kMmaChunk + d + m.fn);
      for (uint b = 0; b < kMmaKeys / 8; ++b) {
        const bfloat2 k = *reinterpret_cast<threadgroup const bfloat2 *>(keys + (d + m.fm) * kMmaKeys + b * 8 + m.fn);
        sgmatrix::mma_acc<bfloat>(acc[0][b], a[0], k);
        sgmatrix::mma_acc<bfloat>(acc[1][b], a[1], k);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; ++i) {
    const uint h = (sg * 2 + i) * 8 + m.fm;
    if (h >= p.heads) continue;
    device float *row_scores = scores + (ulong(row) * p.heads + h) * p.key_stride;
    for (uint b = 0; b < kMmaKeys / 8; ++b) {
      const uint k = first + b * 8 + m.fn;
      if (k < count) row_scores[k] = acc[i][b].x * p.scale;
      if (k + 1 < count) row_scores[k + 1] = acc[i][b].y * p.scale;
    }
  }
}
kernel void latent_attention_576_scores_mma_cached(device const bfloat *q [[buffer(0)]],
                                        device const bfloat *window [[buffer(1)]],
                                        device const uint *indices [[buffer(2)]],
                                        device const uint *counts [[buffer(3)]], device float *scores [[buffer(4)]],
                                        constant LatentAttentionParams &p [[buffer(5)]],
                                        constant ulong *cache [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat queries[kMmaHeads * kMmaChunk];
  threadgroup bfloat keys[kMmaChunk * kMmaKeys];
  latent_scores_mma<Hy4CachedKeys>(q, window, cache, indices, counts, scores, p, group, tid, lane, sg, queries,
                                keys);
}

// Each head's output of a row over LATENT_ATTENTION_MMA_VALUES of its latent
// values, in fp32: its weights [heads][keys] (the softmax of its scores) by
// the keys' values, 32 keys at a time staged as fp32 [keys][values]; simdgroup
// sg the heads 16 sg to 16 sg + 15 against every value of the block. Weights
// past the row's count read as zeros, and their keys stage zeros.
template <class Keys, class Out = float>
inline void latent_values_mma(device const float *weights, device const bfloat *window,
                              typename Keys::Source compressed, device const uint *indices, device const uint *counts,
                              device Out *out, constant LatentAttentionParams &p,
                              uint2 group, uint tid, uint lane, uint sg, threadgroup float *values) {
  const uint row = group.x, first = group.y * kMmaValues;
  if (row >= p.rows) return;
  const uint count = counts[row];
  device const uint *row_indices = indices + ulong(row) * p.key_stride;
  device const float *row_weights = weights + ulong(row) * p.heads * p.key_stride;
  // The thread's share of the staging: key tid / 4's 16 values of the block.
  const uint stage = tid / 4, part = (tid % 4) * 16;
  const sgmatrix::Lane m = sgmatrix::lane_map(lane);
  float2 acc[2][kMmaValues / 8];
  for (uint a = 0; a < 2; ++a)
    for (uint b = 0; b < kMmaValues / 8; ++b) acc[a][b] = 0.0f;
  for (uint block = 0; block < count; block += kMmaValueKeys) {
    const uint k = block + stage;
    const typename Keys::Key key =
        k < count ? latent_key<Keys>(window, compressed, p, row_indices[k]) : typename Keys::Key{};
    for (uint i = 0; i < 16; i += 4)
      *reinterpret_cast<threadgroup float4 *>(values + stage * kMmaValues + part + i) =
          key_live(key) ? float4(key4(key, first + part + i)) : float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 0; step < kMmaValueKeys; step += 8) {
      float2 w[2];
      const uint kw = block + step + m.fn;
      for (uint i = 0; i < 2; ++i) {
        const uint h = (sg * 2 + i) * 8 + m.fm;
        device const float *head = row_weights + ulong(h) * p.key_stride;
        w[i] = float2(h < p.heads && kw < count ? head[kw] : 0.0f, h < p.heads && kw + 1 < count ? head[kw + 1] : 0.0f);
      }
      for (uint b = 0; b < kMmaValues / 8; ++b) {
        const float2 v = *reinterpret_cast<threadgroup const float2 *>(values + (step + m.fm) * kMmaValues + b * 8 + m.fn);
        sgmatrix::mma_acc<float>(acc[0][b], w[0], v);
        sgmatrix::mma_acc<float>(acc[1][b], w[1], v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; ++i) {
    const uint h = (sg * 2 + i) * 8 + m.fm;
    if (h >= p.heads) continue;
    device Out *row_out = out + (ulong(row) * p.heads + h) * kDim + first;
    for (uint b = 0; b < kMmaValues / 8; ++b)
      *reinterpret_cast<device vec<Out, 2> *>(row_out + b * 8 + m.fn) = vec<Out, 2>(acc[i][b]);
  }
}
kernel void latent_attention_576_values_mma_cached(device const float *weights [[buffer(0)]],
                                        device const bfloat *window [[buffer(1)]],
                                        device const uint *indices [[buffer(2)]],
                                        device const uint *counts [[buffer(3)]], device float *out [[buffer(4)]],
                                        constant LatentAttentionParams &p [[buffer(5)]],
                                        constant ulong *cache [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[kMmaValueKeys * kMmaValues];
  latent_values_mma<Hy4CachedKeys>(weights, window, cache, indices, counts, out, p, group, tid, lane, sg,
                                values);
}
// The same, its output rounded to bf16 for the per-head v_b tile on the
// matmul units, which reads bf16 (the values the other per-head kernels round
// the fp32 output to).
kernel void latent_attention_576_values_mma_cached_bf16(device const float *weights [[buffer(0)]],
                                        device const bfloat *window [[buffer(1)]],
                                        device const uint *indices [[buffer(2)]],
                                        device const uint *counts [[buffer(3)]], device bfloat *out [[buffer(4)]],
                                        constant LatentAttentionParams &p [[buffer(5)]],
                                        constant ulong *cache [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[kMmaValueKeys * kMmaValues];
  latent_values_mma<Hy4CachedKeys, bfloat>(weights, window, cache, indices, counts, out, p, group, tid, lane,
                                           sg, values);
}

// The 576-wide matrix passes on the matmul units (MPP tensor ops), Hy4's
// prefill: a threadgroup of four simdgroups (LATENT_ATTENTION_MPP_THREADS),
// two groups of 32 query lines by two halves of LATENT_ATTENTION_MPP_TILE keys
// (scores) or latent values (values). A group is 32 heads of a row: of one
// row a threadgroup, heads 32 g to 32 g + 31 (a layer of more than 32 heads);
// or of two rows, row 2 x + g's (Pair, a layer of at most 32 heads), which
// share a staged tile where their key lists agree (a dense causal list: the
// same keys at the same places) and stage their own otherwise. The queries and
// the weights are read in place; the keys are gathered through a row's list
// into threadgroup memory, two stages of LATENT_ATTENTION_MPP_STEP latent
// values of LATENT_ATTENTION_MPP_TILE keys (scores) or LATENT_ATTENTION_MPP_STEP
// keys of LATENT_ATTENTION_MPP_TILE values (values), the next loaded into
// registers while the units multiply the current one. The values pass reads
// the fp16 weights latent_attention_softmax_half leaves (fp32 weights by bf16
// values take the units' slow path), zero to the next multiple of 32 past a
// row's count. Keys past a row's count stage zeros; heads past p.heads are outside
// the operands' extents and are not stored.
namespace latent_mpp {
using namespace mpp::tensor_ops;
constant constexpr ushort kTile = LATENT_ATTENTION_MPP_TILE, kStep = LATENT_ATTENTION_MPP_STEP, kHalf = kTile / 2;
constant constexpr ushort kGroupHeads = 32, kThreads = LATENT_ATTENTION_MPP_THREADS;
static_assert(kThreads == 128 && kTile * kStep / 8 % kThreads == 0, "four simdgroups stage whole 8-value pieces");

// A threadgroup's two groups: each one's row, its first head, its heads and
// its row's key count (0 for a pair's second row past the step's rows).
struct Groups {
  uint row[2], head0[2], count[2];
  int heads[2];
};
template <bool Pair>
inline Groups groups_of(constant LatentAttentionParams &p, device const uint *counts, uint x) {
  Groups g;
  for (uint i = 0; i < 2; ++i) {
    g.row[i] = Pair ? 2 * x + i : x;
    g.head0[i] = Pair ? 0 : i * kGroupHeads;
    const bool live = g.row[i] < p.rows && g.head0[i] < p.heads;
    g.count[i] = live ? counts[g.row[i]] : 0;
    g.heads[i] = live ? int(min(uint(kGroupHeads), p.heads - g.head0[i])) : 0;
  }
  return g;
}

// The first place below `end` where a pair's key lists differ, end if none,
// from all threads' scan of [begin, end).
inline uint first_difference(device const uint *indices, constant LatentAttentionParams &p, Groups g, uint begin,
                             uint end, uint tid, threadgroup atomic_uint *at) {
  if (tid == 0) atomic_store_explicit(at, end, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uint *a = indices + ulong(g.row[0]) * p.key_stride, *b = indices + ulong(g.row[1]) * p.key_stride;
  for (uint k = begin + tid; k < end; k += kThreads)
    if (a[k] != b[k]) {
      atomic_fetch_min_explicit(at, k, memory_order_relaxed);
      break;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return atomic_load_explicit(at, memory_order_relaxed);
}

template <class Keys, bool Pair>
inline void scores(device const bfloat *q, device const bfloat *window, typename Keys::Source compressed,
                   device const uint *indices, device const uint *counts, device float *scores,
                   constant LatentAttentionParams &p, uint3 group, uint tid, uint sg,
                   threadgroup bfloat *stage, threadgroup atomic_uint *differ) {
  constexpr ushort rowPieces = kStep / 8, per = kTile * kStep / 8 / kThreads, qPieces = kStep / 8;
  static_assert(2 * kGroupHeads * qPieces == kThreads, "a thread stages a piece of a step's queries");
  constexpr uint width = Keys::width(), steps = width / kStep;
  static_assert(width % kStep == 0, "whole stages");
  const Groups g = groups_of<Pair>(p, counts, group.x);
  const uint first = group.y * kTile, mine = sg / 2, key0 = (sg % 2) * kHalf;
  if (first >= max(g.count[0], g.count[1])) return;   // uniform per threadgroup
  // A row's steps over the width in p.score_splits parts, a threadgroup each
  // (a pair's in one): the units' products of a step wait on the step
  // before's, so a decode step's few threadgroups otherwise take all 36 in
  // turn. Part s writes its sums at row s * p.rows + row.
  const uint parts = Pair ? 1u : max(p.score_splits, 1u), part = Pair ? 0u : group.z;
  const uint stepBegin = part * steps / parts, stepEnd = (part + 1) * steps / parts;
  // A pair shares the tile's keys where both lists hold the same ones.
  const uint shorter = min(g.count[0], g.count[1]);
  const bool shared = !Pair || first >= shorter ||
                      first_difference(indices, p, g, first, min(first + kTile, shorter), tid, differ) >=
                          min(first + kTile, shorter);
  // The queries' step of each group, staged beside the keys' (two stages of
  // [2 groups][kGroupHeads heads][kStep], zero past a group's heads): read
  // in place from device memory, the units wait on each step's queries.
  threadgroup bfloat *qstage = stage + 2 * kStep * kTile;
  const uint qgroup = tid / (kThreads / 2), qhead = tid % (kThreads / 2) / qPieces;
  device const bfloat *qline =
      int(qhead) < g.heads[qgroup]
          ? q + (ulong(g.row[qgroup]) * p.heads + g.head0[qgroup] + qhead) * width + tid % qPieces * 8
          : nullptr;
  constexpr auto descriptor =
      matmul2d_descriptor(kGroupHeads, kHalf, kStep, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{kStep, kTile},
                                                                array<int, 2>{1, kStep});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(stage + kStep * kTile, dextents<int, 2>{kStep, kTile},
                                                                array<int, 2>{1, kStep});
  auto b0 = bt0.slice<kStep, kHalf>(0, key0), b1 = bt1.slice<kStep, kHalf>(0, key0);
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> a0(
      qstage + mine * kGroupHeads * kStep, dextents<int, 2>{kStep, kGroupHeads}, array<int, 2>{1, kStep});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> a1(
      qstage + (2 + mine) * kGroupHeads * kStep, dextents<int, 2>{kStep, kGroupHeads}, array<int, 2>{1, kStep});
  auto acc = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  // Passes: one over the shared tile (the longer list's), else one a row of
  // the pair, its group alone multiplying.
  const uint passes = shared ? 1 : 2;
  for (uint pass = 0; pass < passes; ++pass) {
    const uint list = shared ? (g.count[1] > g.count[0] ? 1 : 0) : pass;
    const uint count = g.count[list];
    const bool runs = g.heads[mine] && (shared || mine == pass) && first < g.count[mine];   // uniform per simdgroup
    if (!shared && first >= count) continue;   // uniform per threadgroup
    // Piece i of thread tid: key (tid + i * kThreads) / rowPieces of the tile,
    // its 8 values at the piece's place in the step.
    typename Keys::Key key[per];
#pragma unroll
    for (ushort i = 0; i < per; ++i) {
      const uint k = first + (tid + i * kThreads) / rowPieces;
      key[i] = k < count ? key_offset(latent_key<Keys>(window, compressed, p,
                                                       indices[ulong(g.row[list]) * p.key_stride + k]),
                                      (tid + i * kThreads) % rowPieces * 8)
                         : typename Keys::Key{};
    }
    bfloat4 next[per][2], nextq[2];
    const auto load = [&](uint step) __attribute__((always_inline)) {
#pragma unroll
      for (ushort i = 0; i < per; ++i) {
        next[i][0] = key_live(key[i]) ? key4(key[i], step * kStep) : bfloat4(bfloat(0.0f));
        next[i][1] = key_live(key[i]) ? key4(key[i], step * kStep + 4) : bfloat4(bfloat(0.0f));
      }
      device const bfloat4 *at = reinterpret_cast<device const bfloat4 *>(qline + step * kStep);
      nextq[0] = qline ? at[0] : bfloat4(bfloat(0.0f));
      nextq[1] = qline ? at[1] : bfloat4(bfloat(0.0f));
    };
    // A second pass rewrites the stages the first one's last steps read.
    if (pass) threadgroup_barrier(mem_flags::mem_threadgroup);
    load(stepBegin);
    for (uint step = stepBegin; step < stepEnd; ++step) {
      threadgroup bfloat *buf = stage + (step & 1) * (kStep * kTile);
#pragma unroll
      for (ushort i = 0; i < per; ++i) {
        const uint piece = tid + i * kThreads;
        *reinterpret_cast<threadgroup bfloat4 *>(buf + piece * 8) = next[i][0];
        *reinterpret_cast<threadgroup bfloat4 *>(buf + piece * 8 + 4) = next[i][1];
      }
      threadgroup bfloat *qbuf = qstage + (step & 1) * (2 * kGroupHeads * kStep) + tid * 8;
      *reinterpret_cast<threadgroup bfloat4 *>(qbuf) = nextq[0];
      *reinterpret_cast<threadgroup bfloat4 *>(qbuf + 4) = nextq[1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (step + 1 < stepEnd) load(step + 1);
      if (runs) {
        if (step & 1) operation.run(a1, b1, acc); else operation.run(a0, b0, acc);
      }
      // The stage this step read is rewritten two steps on, after the next step's barrier.
    }
  }
  if (!g.heads[mine]) return;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint h = g.head0[mine] + index[1], k = first + key0 + index[0];
    if (h < p.heads && k < g.count[mine])
      scores[((ulong(part) * p.rows + g.row[mine]) * p.heads + h) * p.key_stride + k] = acc[i] * p.scale;
  }
}

template <class Keys, bool Pair, class Out>
inline void values(device const half *weights, device const bfloat *window, typename Keys::Source compressed,
                   device const uint *indices, device const uint *counts, device Out *out,
                   constant LatentAttentionParams &p, uint3 group, uint tid, uint sg,
                   threadgroup bfloat *stage, threadgroup atomic_uint *differ) {
  constexpr ushort rowPieces = kTile / 8, per = kTile * kStep / 8 / kThreads;
  static_assert(kDim % kTile == 0, "whole tiles");
  const Groups g = groups_of<Pair>(p, counts, group.x);
  const uint first = group.y * kTile, mine = sg / 2, value0 = (sg % 2) * kHalf;
  if (first >= kDim || (!g.heads[0] && !g.heads[1])) return;   // uniform per threadgroup
  // Each head's fp16 weights start its line of 2 * key_stride halves, zero
  // past its count to the next whole step.
  auto a = tensor(const_cast<device half *>(weights) + (ulong(g.row[mine]) * p.heads + g.head0[mine]) * 2 * p.key_stride,
                  dextents<int, 2>{int(2 * p.key_stride), max(g.heads[mine], 1)},
                  array<int, 2>{1, int(2 * p.key_stride)});
  constexpr auto descriptor =
      matmul2d_descriptor(kGroupHeads, kHalf, kStep, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{kTile, kStep},
                                                                array<int, 2>{1, kTile});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(stage + kStep * kTile, dextents<int, 2>{kTile, kStep},
                                                                array<int, 2>{1, kTile});
  auto b0 = bt0.slice<kHalf, kStep>(value0, 0), b1 = bt1.slice<kHalf, kStep>(value0, 0);
  auto acc = operation.template get_destination_cooperative_tensor<
      decltype(a.template slice<kStep, dynamic_extent>(0, 0)), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  // Jobs, each a step of kStep keys staged once: the steps both rows of a
  // pair hold the same keys at (before the first place their lists differ,
  // within the shorter one), multiplied by both groups; then each row's own
  // remaining steps, by its group alone. One row's are all its own.
  const uint steps0 = (g.count[0] + kStep - 1) / kStep, steps1 = (g.count[1] + kStep - 1) / kStep;
  uint common = 0;
  if (Pair && g.count[1]) {
    const uint shorter = min(g.count[0], g.count[1]);
    common = first_difference(indices, p, g, 0, shorter, tid, differ) / kStep;
  }
  const uint own0 = steps0 - common, jobs = common + own0 + (Pair ? steps1 - common : 0);
  // A row's jobs in p.splits parts, a threadgroup each (a pair's in one): a
  // decode step's few rows otherwise walk every key of a row in one
  // threadgroup, a step at a time, while most of the GPU idles. Each part's
  // sums go apart, [rows][splits][heads][LATENT_ATTENTION_DIM], for
  // latent_attention_sum.
  const uint parts = Pair ? 1u : max(p.splits, 1u), part = Pair ? 0u : group.z;
  const uint jobBegin = part * jobs / parts, jobEnd = (part + 1) * jobs / parts;
  // Job j: its step, the row whose keys it stages, and the groups that multiply.
  struct Job {
    uint step, list;
    bool both;
  };
  const auto job_of = [&](uint j) __attribute__((always_inline)) {
    if (j < common) return Job{j, 0, true};
    if (j < common + own0) return Job{j, 0, !Pair};
    return Job{j - own0, 1, false};
  };
  bfloat4 next[per][2];
  // Piece i of thread tid: key (tid + i * kThreads) / rowPieces of the step,
  // its 8 values at the piece's place in the tile.
  const auto load = [&](uint j) __attribute__((always_inline)) {
    const Job job = job_of(j);
    device const uint *row_indices = indices + ulong(g.row[job.list]) * p.key_stride;
#pragma unroll
    for (ushort i = 0; i < per; ++i) {
      const uint piece = tid + i * kThreads, k = job.step * kStep + piece / rowPieces;
      if (k < g.count[job.list]) {
        const auto key = latent_key<Keys>(window, compressed, p, row_indices[k]);
        next[i][0] = key4(key, first + piece % rowPieces * 8);
        next[i][1] = key4(key, first + piece % rowPieces * 8 + 4);
      } else {
        next[i][0] = next[i][1] = bfloat4(bfloat(0.0f));
      }
    }
  };
  if (jobBegin < jobEnd) load(jobBegin);
  for (uint j = jobBegin; j < jobEnd; ++j) {
    const Job job = job_of(j);
    threadgroup bfloat *buf = stage + (j & 1) * (kStep * kTile);
#pragma unroll
    for (ushort i = 0; i < per; ++i) {
      const uint piece = tid + i * kThreads;
      *reinterpret_cast<threadgroup bfloat4 *>(buf + piece * 8) = next[i][0];
      *reinterpret_cast<threadgroup bfloat4 *>(buf + piece * 8 + 4) = next[i][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j + 1 < jobEnd) load(j + 1);
    if (g.heads[mine] && (job.both || job.list == mine)) {   // uniform per simdgroup
      auto a_slice = a.template slice<kStep, dynamic_extent>(job.step * kStep, 0);
      if (j & 1) operation.run(a_slice, b1, acc); else operation.run(a_slice, b0, acc);
    }
  }
  if (!g.heads[mine]) return;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint h = g.head0[mine] + index[1];
    if (h < p.heads)
      out[((ulong(g.row[mine]) * parts + part) * p.heads + h) * kDim + first + value0 + index[0]] =
          Out(acc[i] * (1.0f / LATENT_ATTENTION_MPP_WEIGHT_SCALE));
  }
}

} // namespace latent_mpp

// The scores pass's stages: two of the keys', then two of the queries'.
#define LATENT_MPP_SCORE_STAGE (2 * LATENT_ATTENTION_MPP_STEP * (LATENT_ATTENTION_MPP_TILE + 64))
#define LATENT_MPP_SCORES_CACHED(NAME, PAIR, KEYS)                                                                \
  kernel void NAME(device const bfloat *q [[buffer(0)]], device const bfloat *window [[buffer(1)]],               \
                   device const uint *indices [[buffer(2)]], device const uint *counts [[buffer(3)]],             \
                   device float *scores [[buffer(4)]], constant LatentAttentionParams &p [[buffer(5)]],           \
                   constant ulong *cache [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],             \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {        \
    threadgroup bfloat stage[LATENT_MPP_SCORE_STAGE];                                                             \
    threadgroup atomic_uint differ;                                                                               \
    latent_mpp::scores<KEYS, PAIR>(q, window, cache, indices, counts, scores, p, group, tid, sg, stage, &differ); \
  }
#define LATENT_MPP_VALUES_CACHED(NAME, PAIR, OUT, KEYS)                                                           \
  kernel void NAME(device const half *weights [[buffer(0)]], device const bfloat *window [[buffer(1)]],           \
                   device const uint *indices [[buffer(2)]], device const uint *counts [[buffer(3)]],             \
                   device OUT *out [[buffer(4)]], constant LatentAttentionParams &p [[buffer(5)]],                \
                   constant ulong *cache [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],             \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {        \
    threadgroup bfloat stage[2 * LATENT_ATTENTION_MPP_STEP * LATENT_ATTENTION_MPP_TILE];                          \
    threadgroup atomic_uint differ;                                                                               \
    latent_mpp::values<KEYS, PAIR, OUT>(weights, window, cache, indices, counts, out, p, group, tid, sg, stage,   \
                                        &differ);                                                                 \
  }
#define LATENT_MPP_FAMILY(PAIR, SUFFIX)                                                                             \
  LATENT_MPP_SCORES_CACHED(latent_attention_576_scores_mpp##SUFFIX##_cached, PAIR, Hy4CachedKeys)                 \
  LATENT_MPP_VALUES_CACHED(latent_attention_576_values_mpp##SUFFIX##_cached, PAIR, float, Hy4CachedKeys)          \
  LATENT_MPP_VALUES_CACHED(latent_attention_576_values_mpp##SUFFIX##_cached_bf16, PAIR, bfloat, Hy4CachedKeys)
LATENT_MPP_FAMILY(true, _pair)
LATENT_MPP_FAMILY(false, )
#undef LATENT_MPP_FAMILY

// Hy4's passes over its pages of each format of one width for keys and
// values (kv_latent.h SPLASH_KV_LATENT_FORMATS, Hy4CachedLatentKeys), named
// _cached_ and the format's name: the head-parallel decode scores, the decode
// values, the matrix passes and the matmul units' passes, each values pass
// with fp32 and bf16 output.
#define LATENT_CACHED_FORMAT(name, CacheElement, ...)                                                             \
  kernel void latent_attention_576_scores_heads_cached_##name(                                                    \
      device const bfloat *q [[buffer(0)]], device const bfloat *window [[buffer(1)]],                            \
      device const uint *indices [[buffer(2)]], device const uint *counts [[buffer(3)]],                          \
      device float *scores [[buffer(4)]], constant LatentAttentionParams &p [[buffer(5)]],                        \
      constant ulong *cache [[buffer(6)]],                                                                        \
      uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                      \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                               \
    latent_scores_heads<Hy4CachedLatentKeys<CacheElement>>(q, window, cache, indices, counts, scores, p,          \
                                                           group, lane, sg);                                      \
  }                                                                                                               \
  kernel void latent_attention_576_values_cached_##name(                                                          \
      device const float *weights [[buffer(0)]], device const bfloat *window [[buffer(1)]],                       \
      device const uint *indices [[buffer(2)]], device const uint *counts [[buffer(3)]],                          \
      device float *out [[buffer(4)]], constant LatentAttentionParams &p [[buffer(5)]],                           \
      constant ulong *cache [[buffer(6)]],                                                                        \
      uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {                   \
    latent_values<Hy4CachedLatentKeys<CacheElement>>(weights, window, cache, indices, counts, out, p, group,      \
                                                     tid);                                                        \
  }                                                                                                               \
  kernel void latent_attention_576_scores_mma_cached_##name(                                                      \
      device const bfloat *q [[buffer(0)]], device const bfloat *window [[buffer(1)]],                            \
      device const uint *indices [[buffer(2)]], device const uint *counts [[buffer(3)]],                          \
      device float *scores [[buffer(4)]], constant LatentAttentionParams &p [[buffer(5)]],                        \
      constant ulong *cache [[buffer(6)]],                                                                        \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                     \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup bfloat queries[kMmaHeads * kMmaChunk];                                                            \
    threadgroup bfloat keys[kMmaChunk * kMmaKeys];                                                                \
    latent_scores_mma<Hy4CachedLatentKeys<CacheElement>>(q, window, cache, indices, counts, scores, p,            \
                                                         group, tid, lane, sg, queries, keys);                    \
  }                                                                                                               \
  LATENT_VALUES_MMA_CACHED(latent_attention_576_values_mma_cached_##name, float, CacheElement)                    \
  LATENT_VALUES_MMA_CACHED(latent_attention_576_values_mma_cached_##name##_bf16, bfloat, CacheElement)            \
  LATENT_MPP_CACHED_FORMAT(_pair, true, name, CacheElement)                                                       \
  LATENT_MPP_CACHED_FORMAT(, false, name, CacheElement)
#define LATENT_VALUES_MMA_CACHED(NAME, OUT, CacheElement)                                                         \
  kernel void NAME(device const float *weights [[buffer(0)]], device const bfloat *window [[buffer(1)]],          \
                   device const uint *indices [[buffer(2)]], device const uint *counts [[buffer(3)]],             \
                   device OUT *out [[buffer(4)]], constant LatentAttentionParams &p [[buffer(5)]],                \
                   constant ulong *cache [[buffer(6)]],                                                           \
                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],        \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {         \
    threadgroup float values[kMmaValueKeys * kMmaValues];                                                         \
    latent_values_mma<Hy4CachedLatentKeys<CacheElement>, OUT>(weights, window, cache, indices, counts, out, p,    \
                                                              group, tid, lane, sg, values);                      \
  }
#define LATENT_MPP_CACHED_FORMAT(SUFFIX, PAIR, name, CacheElement)                                                \
  LATENT_MPP_SCORES_CACHED(latent_attention_576_scores_mpp##SUFFIX##_cached_##name, PAIR,                         \
                           Hy4CachedLatentKeys<CacheElement>)                                                     \
  LATENT_MPP_VALUES_CACHED(latent_attention_576_values_mpp##SUFFIX##_cached_##name, PAIR, float,                  \
                           Hy4CachedLatentKeys<CacheElement>)                                                     \
  LATENT_MPP_VALUES_CACHED(latent_attention_576_values_mpp##SUFFIX##_cached_##name##_bf16, PAIR, bfloat,          \
                           Hy4CachedLatentKeys<CacheElement>)
SPLASH_KV_LATENT_FORMATS(LATENT_CACHED_FORMAT)
#undef LATENT_MPP_CACHED_FORMAT
#undef LATENT_VALUES_MMA_CACHED
#undef LATENT_CACHED_FORMAT
#undef LATENT_MPP_VALUES_CACHED
#undef LATENT_MPP_SCORES_CACHED

// Each head's output of a row from the values pass's parts, parts [rows]
// [splits][heads][LATENT_ATTENTION_DIM], added in part order. A thread per
// four values.
kernel void latent_attention_sum(device const float *parts [[buffer(0)]],
                                 device float *out [[buffer(1)]],
                                 constant LatentAttentionParams &p [[buffer(2)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, i = (group.y * kThreads + tid) * 4, width = p.heads * kDim;
  if (row >= p.rows || i >= width) return;
  device const float *part = parts + ulong(row) * p.splits * width + i;
  float4 sum = 0.0f;
  for (uint s = 0; s < p.splits; ++s) sum += *reinterpret_cast<device const float4 *>(part + ulong(s) * width);
  *reinterpret_cast<device float4 *>(out + ulong(row) * width + i) = sum;
}
// The same for Hy4's matmul units' values pass in parts, whose output is
// bf16 (latent_attention_sum's fp32 output otherwise).
kernel void latent_attention_sum_bf16(device const float *parts [[buffer(0)]],
                                      device bfloat *out [[buffer(1)]],
                                      constant LatentAttentionParams &p [[buffer(2)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, i = (group.y * kThreads + tid) * 4, width = p.heads * kDim;
  if (row >= p.rows || i >= width) return;
  device const float *part = parts + ulong(row) * p.splits * width + i;
  float4 sum = 0.0f;
  for (uint s = 0; s < p.splits; ++s) sum += *reinterpret_cast<device const float4 *>(part + ulong(s) * width);
  *reinterpret_cast<device bfloat4 *>(out + ulong(row) * width + i) = bfloat4(sum);
}
