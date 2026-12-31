#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/draft_context_kv.h"
#include "metal/kernels/common/draft_context_window.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/rms_inverse.h"

__attribute__((always_inline)) inline bfloat4 draft_load_bfloat4(device const bfloat *p) {
  if ((reinterpret_cast<ulong>(p) & (alignof(bfloat4) - 1ul)) == 0ul)
    return *reinterpret_cast<device const bfloat4 *>(p);
  return bfloat4(p[0], p[1], p[2], p[3]);
}

__attribute__((always_inline)) inline void draft_store_bfloat4(device bfloat *p, bfloat4 v) {
  if ((reinterpret_cast<ulong>(p) & (alignof(bfloat4) - 1ul)) == 0ul) {
    *reinterpret_cast<device bfloat4 *>(p) = v;
    return;
  }
  p[0] = v.x;
  p[1] = v.y;
  p[2] = v.z;
  p[3] = v.w;
}

__attribute__((always_inline)) inline float4 draft_load_float4(device const float *p) {
  if ((reinterpret_cast<ulong>(p) & (alignof(float4) - 1ul)) == 0ul)
    return *reinterpret_cast<device const float4 *>(p);
  return float4(*reinterpret_cast<device const packed_float4 *>(p));
}

__attribute__((always_inline)) inline void draft_conv_phase(device const bfloat *input,
                             device const bfloat *dynamic,
                             device const bfloat *base,
                             device const bfloat *residual,
                             device bfloat *output, bool finish, uint hidden,
                             uint rows, uint group_x, uint2 tid) {
#pragma clang fp reassociate(off)
  constexpr uint Taps = SPLASH_DRAFT_CONVOLUTION_TAPS;
  static_assert(SPLASH_DRAFT_CONVOLUTION_STAGES == 2 && Taps == 2 &&
                    SPLASH_DRAFT_CONVOLUTION_GROUP == 16,
                "a stage prepares or finishes; its taps are a row and the "
                "row before over 16-channel groups");
  const uint row = tid.y;
  const uint ch4 = group_x * 32u + tid.x;
  const uint hidden4 = hidden >> 2;
  if (row >= rows || ch4 >= hidden4)
    return;
  const uint channel = ch4 << 2;
  const uint conv_groups = hidden >> 4;
  const uint dynamic_width = conv_groups << 2;
  const uint conv_group = ch4 >> 2;
  const uint kind = finish ? 1u : 0u;
  const float d0 =
      float(dynamic[row * dynamic_width + (kind * Taps) * conv_groups +
                    conv_group]);
  const float d1 =
      row > 0u
          ? float(dynamic[row * dynamic_width +
                          (kind * Taps + 1u) * conv_groups + conv_group])
          : 0.0f;
  const ulong row_at = ulong(row) * hidden + channel;
  const bool vec4_ok =
      ((hidden & 3u) == 0u) &&
      (((reinterpret_cast<ulong>(input) | reinterpret_cast<ulong>(base) |
         reinterpret_cast<ulong>(output) |
         (finish ? reinterpret_cast<ulong>(residual) : 0ul)) &
        7u) == 0u);
  if (vec4_ok) {
    const float4 x0 =
        float4(*reinterpret_cast<device const bfloat4 *>(input + row_at));
    const float4 b0 = float4(*reinterpret_cast<device const bfloat4 *>(
        base + ulong(kind * Taps) * hidden + channel));
    float4 value = x0 * (b0 + float4(d0));
    if (row > 0u) {
      const float4 x1 = float4(*reinterpret_cast<device const bfloat4 *>(
          input + ulong(row - 1u) * hidden + channel));
      const float4 b1 = float4(*reinterpret_cast<device const bfloat4 *>(
          base + ulong(kind * Taps + 1u) * hidden + channel));
      value += x1 * (b1 + float4(d1));
    }
    if (finish)
      value +=
          float4(*reinterpret_cast<device const bfloat4 *>(residual + row_at));
    *reinterpret_cast<device bfloat4 *>(output + row_at) = bfloat4(value);
    return;
  }
  for (uint c = 0u; c < 4u; ++c) {
    const ulong at = row_at + c;
    const uint ch = channel + c;
    float value =
        float(input[at]) * (float(base[ulong(kind * Taps) * hidden + ch]) + d0);
    if (row > 0u) {
      value += float(input[ulong(row - 1u) * hidden + ch]) *
               (float(base[ulong(kind * Taps + 1u) * hidden + ch]) + d1);
    }
    if (finish)
      value += float(residual[at]);
    output[at] = bfloat(value);
  }
}

template <uint QHeads, uint KVHeads, uint Rows, class Epsilon>
inline void draft_qkv_prepare_phase(
    device const bfloat *proposal_qkv, device bfloat *queries,
    device const bfloat *q_norm, device const bfloat *k_norm,
    device const float *rope_cos, device const float *rope_sin,
    device bfloat *query_keys, device bfloat *query_values,
    threadgroup float *reductions, threadgroup bfloat *head, uint group,
    uint thread_index, uint lane, uint simd_group) {
  constexpr uint HeadDim = SPLASH_DRAFT_HEAD_DIMENSION;
  constexpr uint QWidth = draft_attention_width(QHeads), KWidth = KVHeads * HeadDim;
  constexpr uint PackedWidth = QWidth + 2 * KWidth;
  constexpr uint QueryTasks = Rows * QHeads;
  constexpr uint Tasks = QueryTasks + Rows * KVHeads;

  const uint element = group * 256 + thread_index;
  if (element < Rows * KVHeads * HeadDim) {
    uint row = element / (KVHeads * HeadDim);
    uint remainder = element % (KVHeads * HeadDim);
    uint attention_head = remainder / HeadDim;
    uint dim = remainder % HeadDim;
    query_values[(attention_head * HeadDim + dim) * Rows + row] =
        proposal_qkv[row * PackedWidth + QWidth + KWidth + remainder];
  }

  // The condition is uniform across the threadgroup, so every thread meets the task's barriers.
  if (group < Tasks) {
    const uint task = group;
    bool query = task < QueryTasks;
    uint local_task = query ? task : task - QueryTasks;
    uint heads = query ? QHeads : KVHeads;
    uint row = local_task / heads;
    uint attention_head = local_task % heads;
    device const bfloat *source =
        query ? proposal_qkv + row * PackedWidth + attention_head * HeadDim
              : proposal_qkv + row * PackedWidth + QWidth +
                    attention_head * HeadDim;
    device const bfloat *weight = query ? q_norm : k_norm;
    device bfloat *destination = (query ? queries : query_keys) +
                                 (attention_head * Rows + row) * HeadDim;

    float value = thread_index < HeadDim ? float(source[thread_index]) : 0.0f;
    const float inverse = rms_inverse_of_sums<8, Epsilon>(value * value, HeadDim,
                                                          reductions, thread_index, lane,
                                                          simd_group);
    if (thread_index < HeadDim)
      head[thread_index] = bfloat(value * inverse * float(weight[thread_index]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index < HeadDim / 2) {
      float first = float(head[thread_index]);
      float second = float(head[thread_index + HeadDim / 2]);
      float cosine = rope_cos[row * SPLASH_DRAFT_ROPE_PAIRS + thread_index];
      float sine = rope_sin[row * SPLASH_DRAFT_ROPE_PAIRS + thread_index];
      destination[thread_index] = bfloat(first * cosine - second * sine);
      destination[thread_index + HeadDim / 2] =
          bfloat(second * cosine + first * sine);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Grid (path row, KV head) by lanes; path row i is the i-th set bit of the lane's retained rows.
template <uint KVHeads, class Epsilon>
inline void draft_context_kv_commit_body(
    device const bfloat *context_kv, device const bfloat *k_norm,
    device const float *rope_cos, device const float *rope_sin,
    device bfloat *keys, device bfloat *values,
    device const uint *retained_rows, device const SplashLaneRows *lane_rows,
    constant DraftContextBatchParams &params, uint2 group, uint thread_index,
    uint lane, uint simd_group, threadgroup float *reductions,
    threadgroup bfloat *normalized) {
  constexpr uint RowWidth = 2 * KVHeads * SPLASH_DRAFT_HEAD_DIMENSION;
  constexpr uint RopeLaneStride =
      SPLASH_TARGET_VERIFY_ROWS * SPLASH_DRAFT_ROPE_PAIRS;
  const uint batch = group.y, row = group.x / KVHeads;
  uint path = retained_rows[batch];
  if (row >= min(uint(popcount(path)), lane_rows[batch].rows))
    return;
  for (uint earlier = 0; earlier < row; ++earlier)
    path &= path - 1;
  const ulong rope = ulong(batch) * RopeLaneStride + row * SPLASH_DRAFT_ROPE_PAIRS;
  draft_context_kv_phase<KVHeads, Epsilon>(
      context_kv + (ulong(lane_rows[batch].first) + ctz(path)) * RowWidth,
      k_norm, rope_cos + rope, rope_sin + rope, keys, values,
      params.start_position[batch] + row, group.x % KVHeads, thread_index,
      lane, simd_group, reductions, normalized);
}

// `lanes` holds each lane's key ring, then its value ring, of the layer.
#define SPLASH_DRAFT_CONTEXT_KV_COMMIT(NAME, KV_HEADS, EPSILON)                \
  kernel void NAME(                                                            \
      device const bfloat *context_kv [[buffer(0)]],                           \
      device const bfloat *k_norm [[buffer(1)]],                               \
      device const float *rope_cos [[buffer(2)]],                              \
      device const float *rope_sin [[buffer(3)]],                              \
      device const uint *retained_rows [[buffer(4)]],                          \
      device const SplashLaneRows *lane_rows [[buffer(5)]],                    \
      constant DraftContextBatchParams &params [[buffer(6)]],                  \
      constant ulong *lanes [[buffer(7)]],                                     \
      uint2 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    const uint batch = group.y;                                                \
    device bfloat *keys = splash_lane_buffer<bfloat>(lanes, batch, 2, 0);      \
    device bfloat *values = splash_lane_buffer<bfloat>(lanes, batch, 2, 1);    \
    threadgroup float reductions[8];                                           \
    threadgroup bfloat normalized[SPLASH_DRAFT_HEAD_DIMENSION];                \
    draft_context_kv_commit_body<KV_HEADS, EPSILON>(                           \
        context_kv, k_norm, rope_cos, rope_sin, keys, values, retained_rows,   \
        lane_rows, params, group, thread_index, lane, simd_group, reductions,  \
        normalized);                                                           \
  }

// _e5: a key norm of epsilon 1e-5.
#define SPLASH_DRAFT_CONTEXT_KV_COMMIT_PAIR(q, kv, suffix, kv_suffix)         \
  SPLASH_DRAFT_CONTEXT_KV_COMMIT(draft_context_kv_commit##kv_suffix, kv, RmsEpsilon)
SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_CONTEXT_KV_COMMIT_PAIR)
#undef SPLASH_DRAFT_CONTEXT_KV_COMMIT_PAIR
SPLASH_DRAFT_CONTEXT_KV_COMMIT(draft_context_kv_commit_e5, SPLASH_DRAFT_KV_HEADS, RmsEpsilonE5)

// Stores each lane's retained rows, in path order, in its context window.
kernel void draft_context_window_commit(
    device const bfloat *context [[buffer(0)]], device uchar *window [[buffer(1)]],
    device const uint *retained_rows [[buffer(2)]],
    device const SplashLaneRows *lane_rows [[buffer(3)]],
    constant DraftContextWindowParams &params [[buffer(4)]],
    uint threadgroup_index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  DraftContextGroup at;
  if (!draft_context_group(params, threadgroup_index, simd_group, at))
    return;
  uint path = retained_rows[0];
  if (at.row >= min(uint(popcount(path)), lane_rows[0].rows))
    return;
  for (uint earlier = 0; earlier < at.row; ++earlier)
    path &= path - 1;
  // The store reads row at.row, which is at or past the lane's path row.
  draft_context_store(context + (ulong(lane_rows[0].first) + ctz(path) - at.row) * params.width, window, params,
                      at, lane);
}

// Live ring tiles are dealt round-robin, the last split adds the current rows, and partials stay unnormalized fp32.
//
// Simdgroup s scores keys 16 s to 16 s + 15 of a tile for all 32 rows and adds
// all 128 keys to dimensions 16 s to 16 s + 15, on matmul2d(32, 16, 128,
// execution_simdgroup), whose destination a lane holds alike in either
// family's layout (matmul_lanes.h): rows y + 8 r, r < 4, as elements 4 r to
// 4 r + 3, each at the same four of the simdgroup's sixteen columns, the four
// lanes of a row differing in bits 0 and 3, and runs of at least two adjacent
// columns from an even one. So a row's softmax runs in the registers of its
// scores and of its running output alike, and the simdgroups agree on its tile
// maximum through threadgroup memory: every simdgroup computes the same
// maximum, scale and running maximum of a row from the same eight partial
// maxima, and keeps its own partial row sum, which the end adds up in
// simdgroup order.
template <uint Rows, bool Causal>
inline void draft_attention_split_phase(
    device bfloat *queries, device bfloat *keys, device bfloat *values,
    device bfloat *query_keys, device bfloat *query_values,
    device float *partial, uint value_stride, uint cache_length, uint split, uint splits,
    threadgroup float *workspace,
    uint thread_index, uint lane, uint simd_group) {
  constexpr ushort M = SPLASH_DRAFT_ATTENTION_ROWS, N = SPLASH_DRAFT_ATTENTION_TILE,
                   HalfN = N / 2, D = SPLASH_DRAFT_HEAD_DIMENSION, Simdgroups = 8, Slice = N / Simdgroups;
  static_assert(M == 32u && D == N && HalfN == 64u && (Rows == 8u || Rows == 16u),
                "a lane's four rows y + 8 r of 32 map to one or two proposal rows");
  constexpr uint Window = SPLASH_DRAFT_SLIDING_WINDOW;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kScaleLog2 = 0.08838834765f * kLog2E;
  uint common_start =
      cache_length >= Window - 1 ? cache_length - (Window - 1) : 0;
  uint old_count = cache_length - common_start;
  uint physical_start = common_start % Window;
  // Live tiles: [0, wrapped) when the window wraps, then [resume, tail_end), none twice.
  uint physical_end = physical_start + old_count;
  uint wrapped =
      physical_end > Window ? (physical_end - Window + N - 1) / N : 0;
  uint tail_end = (min(physical_end, Window) + N - 1) / N;
  uint resume = max(physical_start / N, wrapped);
  uint live_tiles = wrapped + tail_end - resume;
  // A split with nothing to add leaves only row maxima of -inf, which the reduce skips.
  if (split >= live_tiles && split + 1 != splits) {
    if (thread_index < M)
      partial[M * D + thread_index] = -INFINITY;
    return;
  }
  // Exact 8 KiB workspace (32 * 64 floats = 8,192 B): holds each simdgroup's
  // copy of the eight simdgroups' partial row maxima (float s' at row * 64 +
  // 8 s + s'), and then stages the tile's fp32 probabilities in two 64-key
  // halves [32 rows][64 keys] (simdgroups 0..3, then 4..7) so multi-threadgroup
  // residency is unlocked without rounding probabilities to bf16.
  auto qt = tensor(queries, extents<int, D, M>(), array<int, 2>{1, D});
  auto pt64 = tensor(workspace, extents<int, HalfN, M>(), array<int, 2>{1, HalfN});
  const auto key_slice = [&](uint slot) __attribute__((always_inline)) {
    return tensor(keys + (slot + simd_group * Slice) * D, extents<int, D, Slice>(), array<int, 2>{1, D});
  };
  const auto value_slice64 = [&](uint slot) __attribute__((always_inline)) {
    return tensor(values + slot + simd_group * Slice * value_stride, extents<int, HalfN, Slice>(),
                  array<int, 2>{1, int(value_stride)});
  };
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, Slice, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, Slice, HalfN, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<pv_descriptor, execution_simdgroup> pv;
  // A lane's elements of the 32 x 16 destination: M * Slice / 32.
  constexpr ushort Elements = M * Slice / 32;
  static_assert(Elements == 16, "a lane holds four rows of four columns");
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(pt64), decltype(value_slice64(0)), float>();
#pragma unroll
  for (ushort e = 0; e < Elements; ++e)
    running[e] = 0.0f;
  // The lane's rows y + 8 r and its four of the simdgroup's sixteen columns.
  ushort row[4], column[4];
#pragma unroll
  for (ushort r = 0; r < 4; ++r)
    row[r] = ushort(running.get_multidimensional_index(4 * r)[1]);
#pragma unroll
  for (ushort i = 0; i < 4; ++i)
    column[i] = ushort(running.get_multidimensional_index(i)[0]);
  // The lane's place, 0 to 3, among the four lanes of its rows (bits 0 and 3).
  const ushort sub = ushort((lane & 1u) | ((lane >> 2) & 2u));
  // For Rows == 8, all four rows share proposal_row == row[0];
  // for Rows == 16, r in {0, 2} has proposal_row = row[0] and r in {1, 3} has 8 + row[0].
  const uint proposal_row0 = row[0];
  const uint query_position0 = cache_length + proposal_row0;
  const uint row_start0 =
      query_position0 >= Window - 1 ? query_position0 - (Window - 1) : 0;
  const uint hidden_prefix0 = row_start0 - common_start;
  const uint proposal_row1 = Rows == 16u ? (8u + proposal_row0) : proposal_row0;
  const uint query_position1 = cache_length + proposal_row1;
  const uint row_start1 =
      query_position1 >= Window - 1 ? query_position1 - (Window - 1) : 0;
  const uint hidden_prefix1 = row_start1 - common_start;
  // Row maxima (log2 domain), equal in every simdgroup, and the simdgroup's
  // partial row sums over its keys, in registers.
  float row_max_log2[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float row_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  bool has_history = false;

  for (uint tile = split; tile < live_tiles; tile += splits) {
    uint slot = (tile < wrapped ? tile : resume + tile - wrapped) * N;
    auto kt = key_slice(slot);
    auto scores =
        qk.template get_destination_cooperative_tensor<decltype(qt), decltype(kt), float>();
    qk.run(qt, kt, scores);

    // A tile that does not straddle physical_start maps to one contiguous
    // logical range; when that range lies past every row's hidden prefix
    // (at most Rows - 1) and inside the old window, no key is masked.
    bool unmasked = false;
    if (!(slot < physical_start && physical_start < slot + N)) {
      uint base_logical = slot >= physical_start ? slot - physical_start
                                                 : slot + Window - physical_start;
      unmasked = base_logical >= Rows - 1 && base_logical + N <= old_count;
    }
    bool valid0[4];
    bool valid1[4];
    if (unmasked) {
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        valid0[i] = true;
        valid1[i] = true;
      }
    } else {
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        uint key = slot + simd_group * Slice + column[i];
        uint logical_key = key >= physical_start
                               ? key - physical_start
                               : key + Window - physical_start;
        valid0[i] = logical_key < old_count && logical_key >= hidden_prefix0;
        if constexpr (Rows == 16u)
          valid1[i] = logical_key < old_count && logical_key >= hidden_prefix1;
        else
          valid1[i] = valid0[i];
      }
    }
    float partial_max[4];
#pragma unroll
    for (ushort r = 0; r < 4; ++r) {
      float largest = -INFINITY;
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        const bool is_valid = (Rows == 16u && (r & 1u)) ? valid1[i] : valid0[i];
        const float score = is_valid ? scores[4 * r + i] * kScaleLog2 : -INFINITY;
        scores[4 * r + i] = score;
        largest = max(largest, score);
      }
      partial_max[r] = matmul_row_max(largest);
    }
    if (has_history)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every simdgroup's copy of this simdgroup's maxima, two copies a lane.
#pragma unroll
    for (ushort r = 0; r < 4; ++r)
#pragma unroll
      for (ushort c = 0; c < 2; ++c)
        workspace[row[r] * 64 + (2 * sub + c) * 8 + simd_group] = partial_max[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale[4];
    bool rescale = false;
#pragma unroll
    for (ushort r = 0; r < 4; ++r) {
      threadgroup const float4 *maxima =
          reinterpret_cast<threadgroup const float4 *>(workspace + row[r] * 64 + simd_group * 8);
      const float4 both = max(maxima[0], maxima[1]);
      const float tile_max = max(max(both.x, both.y), max(both.z, both.w));
      const float next_max = max(row_max_log2[r], tile_max);
      const bool empty = next_max == -INFINITY;
      scale[r] = (empty || !has_history || row_max_log2[r] == -INFINITY)
                     ? 1.0f
                     : fast::exp2(row_max_log2[r] - next_max);
      float tile_sum = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        const bool is_valid = (Rows == 16u && (r & 1u)) ? valid1[i] : valid0[i];
        const float prob = (!empty && is_valid) ? fast::exp2(scores[4 * r + i] - next_max) : 0.0f;
        scores[4 * r + i] = prob;
        tile_sum += prob;
      }
      row_sum[r] = row_sum[r] * scale[r] + matmul_row_sum(tile_sum);
      row_max_log2[r] = next_max;
      rescale = rescale || scale[r] != 1.0f;
    }
    if (has_history && rescale) {
#pragma unroll
      for (ushort e = 0; e < Elements; ++e)
        running[e] *= scale[e / 4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group < 4u) {
#pragma unroll
      for (ushort e = 0; e < Elements; e += 2) {
        const auto index = scores.get_multidimensional_index(e);
        *reinterpret_cast<threadgroup float2 *>(workspace + index[1] * HalfN + simd_group * Slice + index[0]) =
            float2(scores[e], scores[e + 1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto vt0 = value_slice64(slot);
    pv.run(pt64, vt0, running);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group >= 4u) {
#pragma unroll
      for (ushort e = 0; e < Elements; e += 2) {
        const auto index = scores.get_multidimensional_index(e);
        *reinterpret_cast<threadgroup float2 *>(workspace + index[1] * HalfN + (simd_group - 4u) * Slice + index[0]) =
            float2(scores[e], scores[e + 1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto vt1 = value_slice64(slot + HalfN);
    pv.run(pt64, vt1, running);
    has_history = true;
  }

  if (split + 1 == splits) {
    // Query K/V holds the block's rows (8 or 16): their scores [32][Rows]
    // (1 or 2 KiB), fp32 probabilities padded to K=16 [32][16] (2 KiB) and
    // bf16 values [128][16] (4 KiB) fit the 8 KiB workspace (<= 8,192 B).
    constexpr ushort CurrentN = Rows;
    constexpr ushort CurrentValueTile = 16;
    static_assert((M * CurrentN + M * CurrentValueTile) * sizeof(float) +
                          D * CurrentValueTile * sizeof(bfloat) <=
                      M * HalfN * sizeof(float),
                  "current scores, fp32 probabilities and values fit the 8 KiB workspace");
    threadgroup float *current_raw_scores = workspace;
    threadgroup float *current_prob_storage = workspace + M * CurrentN;
    threadgroup bfloat *current_values =
        reinterpret_cast<threadgroup bfloat *>(current_prob_storage + M * CurrentValueTile);
    auto current_scores =
        tensor(current_raw_scores, dextents<int, 2>{CurrentN, M},
               array<int, 2>{1, CurrentN});
    constexpr auto current_qk_descriptor =
        matmul2d_descriptor(M, CurrentN, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<current_qk_descriptor, execution_simdgroups<8>> current_qk;
    auto current_kt = tensor(query_keys, dextents<int, 2>{D, CurrentN},
                             array<int, 2>{1, D});
    auto current_k0 = current_kt.slice<D, CurrentN>(0, 0);
    auto current = current_qk.template get_destination_cooperative_tensor<
        decltype(qt), decltype(current_k0), float>();
    current_qk.run(qt, current_k0, current);
    const bfloat4 cv0 = draft_load_bfloat4(query_values + ulong(thread_index) * 4u);
    bfloat4 cv1 = bfloat4(bfloat(0.0f));
    if constexpr (CurrentN == 16u)
      cv1 = draft_load_bfloat4(query_values + ulong(thread_index + 256u) * 4u);
    if (has_history)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    current.store(current_scores.slice<CurrentN, M>(0, 0));
    threadgroup bfloat4 *current_values4 =
        reinterpret_cast<threadgroup bfloat4 *>(current_values);
    if constexpr (CurrentN == 8u) {
      static_assert(D * CurrentN == 256u * 4u, "256 threads load 128 x 8 query_values as bfloat4");
      const uint cv_dim = thread_index >> 1;
      const uint cv_half = thread_index & 1u;
      current_values4[cv_dim * 4u + cv_half] = cv0;
      current_values4[cv_dim * 4u + 2u + cv_half] = bfloat4(bfloat(0.0f));
    } else {
      static_assert(D * CurrentN == 256u * 8u, "256 threads load 128 x 16 query_values as two bfloat4s");
      current_values4[thread_index] = cv0;
      current_values4[thread_index + 256u] = cv1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Every lane takes all CurrentN current keys of each of its rows, so every
    // simdgroup reaches the same maxima and scales; the first one's partial
    // sums count them and its lanes leave the fp32 probabilities.
    float scale[4];
#pragma unroll
    for (ushort r = 0; r < 4; ++r) {
      threadgroup const float4 *raw =
          reinterpret_cast<threadgroup const float4 *>(current_raw_scores + row[r] * CurrentN);
      const uint prop_row = (Rows == 16u && (r & 1u)) ? proposal_row1 : proposal_row0;
      float score[CurrentN];
#pragma unroll
      for (ushort q = 0; q < CurrentN / 4; ++q) {
        const float4 v = raw[q];
        score[4 * q + 0] = v.x;
        score[4 * q + 1] = v.y;
        score[4 * q + 2] = v.z;
        score[4 * q + 3] = v.w;
      }
      float tile_max = -INFINITY;
#pragma unroll
      for (ushort k = 0; k < CurrentN; ++k) {
        const bool visible = !Causal || k <= prop_row;
        score[k] = visible ? score[k] * kScaleLog2 : -INFINITY;
        if (visible)
          tile_max = max(tile_max, score[k]);
      }
      const float next_max = max(row_max_log2[r], tile_max);
      scale[r] = (has_history && row_max_log2[r] != -INFINITY)
                     ? fast::exp2(row_max_log2[r] - next_max)
                     : 0.0f;
      float tile_sum = 0.0f;
#pragma unroll
      for (ushort k = 0; k < CurrentN; ++k) {
        const bool visible = !Causal || k <= prop_row;
        score[k] = visible ? fast::exp2(score[k] - next_max) : 0.0f;
        tile_sum += score[k];
      }
      row_sum[r] = row_sum[r] * scale[r] + (simd_group == 0 ? tile_sum : 0.0f);
      row_max_log2[r] = next_max;
      if (simd_group == 0) {
        float4 quad;
        if constexpr (CurrentN == 8u) {
          quad = sub == 0   ? float4(score[0], score[1], score[2], score[3])
                 : sub == 1 ? float4(score[4], score[5], score[6], score[7])
                            : float4(0.0f);
        } else {
          quad = sub == 0   ? float4(score[0], score[1], score[2], score[3])
                 : sub == 1 ? float4(score[4], score[5], score[6], score[7])
                 : sub == 2 ? float4(score[8], score[9], score[10], score[11])
                            : float4(score[12], score[13], score[14], score[15]);
        }
        *reinterpret_cast<threadgroup float4 *>(current_prob_storage + row[r] * CurrentValueTile + 4 * sub) =
            quad;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_history) {
#pragma unroll
      for (ushort e = 0; e < Elements; ++e)
        running[e] *= scale[e / 4];
    }
    auto current_probabilities =
        tensor(current_prob_storage, extents<int, CurrentValueTile, M>(),
               array<int, 2>{1, CurrentValueTile});
    auto current_v = tensor(current_values + simd_group * Slice * CurrentValueTile,
                            extents<int, CurrentValueTile, Slice>(), array<int, 2>{1, CurrentValueTile});
    constexpr auto current_pv_descriptor =
        matmul2d_descriptor(M, Slice, CurrentValueTile, false, true, false,
                            matmul2d_descriptor::mode::multiply);
    matmul2d<current_pv_descriptor, execution_simdgroup> current_pv;
    // Its destination lies as the running output's, a 32 x 16 one alike.
    auto current_product = current_pv.template get_destination_cooperative_tensor<
        decltype(current_probabilities), decltype(current_v), float>();
    current_pv.run(current_probabilities, current_v, current_product);
#pragma unroll
    for (ushort e = 0; e < Elements; ++e)
      running[e] += current_product[e];
  }

  auto accumulator = tensor(partial + simd_group * Slice, extents<int, Slice, M>(), array<int, 2>{1, D});
  running.store(accumulator);
  // The simdgroups' partial sums of each row, added in simdgroup order, pass
  // through the workspace's first 1 KiB after all prior workspace reads complete.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sub == 0) {
#pragma unroll
    for (ushort r = 0; r < 4; ++r)
      workspace[simd_group * M + row[r]] = row_sum[r];
  }
  constexpr float kLn2 = 0.6931471805599453f;
  if (simd_group == 0 && sub == 0) {
#pragma unroll
    for (ushort r = 0; r < 4; ++r)
      partial[M * D + row[r]] =
          row_max_log2[r] == -INFINITY ? -INFINITY : row_max_log2[r] * kLn2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < M) {
    float total = 0.0f;
#pragma unroll
    for (ushort s = 0; s < Simdgroups; ++s)
      total += workspace[s * M + thread_index];
    partial[M * D + M + thread_index] = total;
  }
}

// Combines the splits in fixed order, so the result does not depend on which finished first; output
// is [proposal row][query head][dim].
template <uint QHeads, uint Rows>
inline void draft_attention_reduce_phase(device const float *partials,
                                         device bfloat *output, uint query_group, uint splits,
                                         uint thread_index, uint lane) {
  constexpr uint M = SPLASH_DRAFT_ATTENTION_ROWS, D = SPLASH_DRAFT_HEAD_DIMENSION,
                 Stride = SPLASH_DRAFT_ATTENTION_PARTIAL_FLOATS;
  constexpr uint Vecs = D / 32;  // 4 float4 vectors per thread (8 threads cover D=128)
  static_assert(SPLASH_DRAFT_ATTENTION_MOST_SPLITS == 16u,
                "8-thread subgroup holds up to 16 splits in two registers per lane");
  const uint row = thread_index >> 3;
  const uint sub = thread_index & 7u;
  const uint base_lane = lane & ~7u;

  const bool has0 = sub < splits;
  const float m0 = has0 ? partials[sub * Stride + M * D + row] : -INFINITY;
  const bool has1 = (sub + 8u) < splits;
  const float m1 = has1 ? partials[(sub + 8u) * Stride + M * D + row] : -INFINITY;
  float maximum = max(m0, m1);
  maximum = max(maximum, simd_shuffle_xor(maximum, 1u));
  maximum = max(maximum, simd_shuffle_xor(maximum, 2u));
  maximum = max(maximum, simd_shuffle_xor(maximum, 4u));

  const float w0 = (has0 && m0 != -INFINITY) ? fast::exp(m0 - maximum) : -1.0f;
  const float s0 = (has0 && m0 != -INFINITY) ? partials[sub * Stride + M * D + M + row] : 0.0f;
  const float w1 = (has1 && m1 != -INFINITY) ? fast::exp(m1 - maximum) : -1.0f;
  const float s1 = (has1 && m1 != -INFINITY) ? partials[(sub + 8u) * Stride + M * D + M + row] : 0.0f;

  float total = 0.0f;
  float4 accumulated[Vecs];
#pragma unroll
  for (uint k = 0; k < Vecs; ++k)
    accumulated[k] = float4(0.0f);
  const uint first_half = min(splits, 8u);
  for (uint split = 0; split < first_half; ++split) {
    const float scale = simd_shuffle(w0, base_lane + split);
    const float split_sum = simd_shuffle(s0, base_lane + split);
    // A split with no visible key contributes nothing rather than
    // exp(-inf - max) times an all-zero accumulator.
    if (scale < 0.0f)
      continue;
    total += scale * split_sum;
    device const float *row_base = partials + ulong(split) * Stride + row * D;
#pragma unroll
    for (uint k = 0; k < Vecs; ++k)
      accumulated[k] += scale * draft_load_float4(row_base + (k * 8u + sub) * 4u);
  }
  for (uint split = 8u; split < splits; ++split) {
    const float scale = simd_shuffle(w1, base_lane + (split - 8u));
    const float split_sum = simd_shuffle(s1, base_lane + (split - 8u));
    if (scale < 0.0f)
      continue;
    total += scale * split_sum;
    device const float *row_base = partials + ulong(split) * Stride + row * D;
#pragma unroll
    for (uint k = 0; k < Vecs; ++k)
      accumulated[k] += scale * draft_load_float4(row_base + (k * 8u + sub) * 4u);
  }
  const uint proposal_row = row % Rows;
  const uint query_head = query_group * (M / Rows) + row / Rows;
  device bfloat *destination = output + ulong(proposal_row * QHeads + query_head) * D;
  const float inv_total = 1.0f / total;
#pragma unroll
  for (uint k = 0; k < Vecs; ++k)
    draft_store_bfloat4(destination + (k * 8u + sub) * 4u, bfloat4(accumulated[k] * inv_total));
}

[[max_total_threads_per_threadgroup(32 * SPLASH_DRAFT_LONG_QUERY_ROWS)]]
kernel void draft_conv(device const bfloat *input [[buffer(0)]],
                       device const bfloat *dynamic [[buffer(1)]],
                       device const bfloat *base [[buffer(2)]],
                       device const bfloat *residual [[buffer(3)]],
                       device bfloat *output [[buffer(4)]],
                       constant DraftConvBatchParams &params [[buffer(5)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint2 tid [[thread_position_in_threadgroup]]) {
  const ulong rows = params.rows, hidden = params.hidden, dynamic_width = draft_dynamic_width(params.hidden);
  uint batch = group.y;
  draft_conv_phase(input + batch * rows * hidden,
                   dynamic + batch * rows * dynamic_width, base,
                   residual + batch * rows * hidden,
                   output + batch * rows * hidden, params.finish != 0,
                   params.hidden, params.rows, group.x, tid);
}

template <uint QHeads, uint KVHeads, ulong Rows, class Epsilon>
inline void draft_attention_qkv_body(
    device const bfloat *proposal_qkv, device bfloat *queries,
    device const bfloat *q_norm, device const bfloat *k_norm,
    device const float *rope_cos, device const float *rope_sin,
    device bfloat *query_keys, device bfloat *query_values, uint2 group,
    uint thread_index, uint lane, uint simd_group,
    threadgroup float *reductions, threadgroup bfloat *head) {
  constexpr ulong HeadDim = SPLASH_DRAFT_HEAD_DIMENSION;
  constexpr ulong Attention = draft_attention_width(QHeads);
  constexpr ulong Packed = draft_qkv_width(QHeads, KVHeads);
  // A lane's RoPE rows hold its verify block's positions, of which the draft takes the first Rows.
  constexpr ulong RopeStride = SPLASH_TARGET_VERIFY_ROWS * SPLASH_DRAFT_ROPE_PAIRS;
  uint batch = group.y;
  draft_qkv_prepare_phase<QHeads, KVHeads, Rows, Epsilon>(
      proposal_qkv + batch * Rows * Packed,
      queries + batch * Rows * Attention, q_norm, k_norm,
      rope_cos + batch * RopeStride, rope_sin + batch * RopeStride,
      query_keys + batch * KVHeads * Rows * HeadDim,
      query_values + batch * KVHeads * HeadDim * Rows, reductions, head,
      group.x, thread_index, lane, simd_group);
}

#define SPLASH_DRAFT_ATTENTION_QKV(NAME, Q_HEADS, KV_HEADS, ROWS, EPSILON)     \
  kernel void NAME(device const bfloat *proposal_qkv [[buffer(0)]],            \
                   device bfloat *queries [[buffer(1)]],                       \
                   device const bfloat *q_norm [[buffer(2)]],                  \
                   device const bfloat *k_norm [[buffer(3)]],                  \
                   device const float *rope_cos [[buffer(4)]],                 \
                   device const float *rope_sin [[buffer(5)]],                 \
                   device bfloat *query_keys [[buffer(6)]],                    \
                   device bfloat *query_values [[buffer(7)]],                  \
                   uint2 group [[threadgroup_position_in_grid]],               \
                   uint thread_index [[thread_index_in_threadgroup]],          \
                   uint lane [[thread_index_in_simdgroup]],                    \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {       \
    threadgroup float reductions[8];                                           \
    threadgroup bfloat head[SPLASH_DRAFT_HEAD_DIMENSION];                      \
    draft_attention_qkv_body<Q_HEADS, KV_HEADS, ROWS, EPSILON>(                \
        proposal_qkv, queries, q_norm, k_norm, rope_cos, rope_sin, query_keys, \
        query_values, group, thread_index, lane, simd_group, reductions,       \
        head);                                                                 \
  }

// _r16: blocks of SPLASH_DRAFT_LONG_QUERY_ROWS; _e5: q/k norms of epsilon 1e-5.
#define SPLASH_DRAFT_ATTENTION_QKV_PAIR(q, kv, suffix, kv_suffix)             \
  SPLASH_DRAFT_ATTENTION_QKV(draft_attention_qkv##suffix, q, kv,              \
                             SPLASH_DRAFT_QUERY_ROWS, RmsEpsilon)             \
  SPLASH_DRAFT_ATTENTION_QKV(draft_attention_qkv##suffix##_r16, q, kv,        \
                             SPLASH_DRAFT_LONG_QUERY_ROWS, RmsEpsilon)
SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_ATTENTION_QKV_PAIR)
#undef SPLASH_DRAFT_ATTENTION_QKV_PAIR
SPLASH_DRAFT_ATTENTION_QKV(draft_attention_qkv_e5, SPLASH_DRAFT_QUERY_HEADS, SPLASH_DRAFT_KV_HEADS,
                           SPLASH_DRAFT_QUERY_ROWS, RmsEpsilonE5)
SPLASH_DRAFT_ATTENTION_QKV(draft_attention_qkv_r16_e5, SPLASH_DRAFT_QUERY_HEADS, SPLASH_DRAFT_KV_HEADS,
                           SPLASH_DRAFT_LONG_QUERY_ROWS, RmsEpsilonE5)

// Grid {query groups, lanes, splits}; the partials follow the grouped queries.
template <uint QHeads, uint KVHeads, ulong Rows, bool Causal>
inline void draft_attention_split_body(
    device bfloat *queries, device bfloat *keys, device bfloat *values,
    device bfloat *query_keys, device bfloat *query_values,
    constant DraftAttentionBatchParams &params, uint3 group,
    uint thread_index, uint lane, uint simd_group,
    threadgroup float *workspace) {
  constexpr uint AttentionM = SPLASH_DRAFT_ATTENTION_ROWS;
  constexpr ulong HeadDim = SPLASH_DRAFT_HEAD_DIMENSION;
  constexpr ulong Attention = draft_attention_width(QHeads);
  constexpr ulong Window = SPLASH_DRAFT_SLIDING_WINDOW;
  constexpr uint Groups = draft_query_groups(QHeads, Rows);
  static_assert(Groups % KVHeads == 0, "a KV head's query heads are whole groups");
  constexpr uint GroupsPerKvHead = Groups / KVHeads;
  uint batch = group.y;
  uint kv_head = group.x / GroupsPerKvHead;
  device float *partials =
      reinterpret_cast<device float *>(queries +
                                       params.lanes * Rows * Attention) +
      ((batch * Groups + group.x) * params.splits + group.z) *
          ulong(SPLASH_DRAFT_ATTENTION_PARTIAL_FLOATS);
  draft_attention_split_phase<Rows, Causal>(
      queries + batch * Rows * Attention + group.x * AttentionM * HeadDim,
      keys + kv_head * Window * HeadDim, values + kv_head * Window * HeadDim,
      query_keys + batch * KVHeads * Rows * HeadDim + kv_head * Rows * HeadDim,
      query_values + batch * KVHeads * HeadDim * Rows +
          kv_head * Rows * HeadDim,
      partials, params.value_stride, params.cache_length[batch], group.z, params.splits,
      workspace, thread_index, lane, simd_group);
}

// `lanes` holds each lane's key ring, then its value ring, of the layer.
#define SPLASH_DRAFT_ATTENTION_SPLIT(NAME, Q_HEADS, KV_HEADS, ROWS, CAUSAL)    \
  kernel void NAME(                                                            \
      device bfloat *queries [[buffer(0)]],                                    \
      device bfloat *query_keys [[buffer(1)]],                                 \
      device bfloat *query_values [[buffer(2)]],                               \
      constant DraftAttentionBatchParams &params [[buffer(3)]],                \
      constant ulong *lanes [[buffer(4)]],                                     \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    constexpr uint AttentionM = SPLASH_DRAFT_ATTENTION_ROWS,                   \
                   AttentionN = SPLASH_DRAFT_ATTENTION_TILE;                   \
    uint batch = group.y;                                                      \
    device bfloat *keys = splash_lane_buffer<bfloat>(lanes, batch, 2, 0);      \
    device bfloat *values = splash_lane_buffer<bfloat>(lanes, batch, 2, 1);    \
    /* 8 KiB: two 64-key halves of fp32 probabilities (draft_attention_split_phase). */ \
    alignas(16) threadgroup float workspace[AttentionM * AttentionN / 2];      \
    draft_attention_split_body<Q_HEADS, KV_HEADS, ROWS, CAUSAL>(               \
        queries, keys, values, query_keys, query_values, params, group,        \
        thread_index, lane, simd_group, workspace);                            \
  }

#define SPLASH_DRAFT_ATTENTION_SPLIT_ROWS(name, q, kv, rows)                  \
  SPLASH_DRAFT_ATTENTION_SPLIT(name, q, kv, rows, false)                       \
  SPLASH_DRAFT_ATTENTION_SPLIT(name##_causal, q, kv, rows, true)
#define SPLASH_DRAFT_ATTENTION_SPLIT_PAIR(q, kv, suffix, kv_suffix)           \
  SPLASH_DRAFT_ATTENTION_SPLIT_ROWS(draft_attention_bf16_split##suffix, q, kv, \
                                    SPLASH_DRAFT_QUERY_ROWS)                   \
  SPLASH_DRAFT_ATTENTION_SPLIT_ROWS(draft_attention_bf16_split##suffix##_r16,  \
                                    q, kv, SPLASH_DRAFT_LONG_QUERY_ROWS)
SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_ATTENTION_SPLIT_PAIR)
#undef SPLASH_DRAFT_ATTENTION_SPLIT_ROWS
#undef SPLASH_DRAFT_ATTENTION_SPLIT_PAIR

template <uint QHeads, ulong Rows>
inline void draft_attention_reduce_body(
    device bfloat *queries, constant DraftAttentionBatchParams &params,
    uint2 group, uint thread_index, uint lane) {
  constexpr ulong Attention = draft_attention_width(QHeads);
  constexpr uint Groups = draft_query_groups(QHeads, Rows);
  uint batch = group.y;
  device const float *partials =
      reinterpret_cast<device const float *>(queries +
                                             params.lanes * Rows * Attention) +
      (batch * Groups + group.x) * params.splits *
          ulong(SPLASH_DRAFT_ATTENTION_PARTIAL_FLOATS);
  draft_attention_reduce_phase<QHeads, Rows>(partials, queries + batch * Rows * Attention,
                                             group.x, params.splits, thread_index, lane);
}

#define SPLASH_DRAFT_ATTENTION_REDUCE(NAME, Q_HEADS, ROWS)                     \
  kernel void NAME(device bfloat *queries [[buffer(0)]],                       \
                   constant DraftAttentionBatchParams &params [[buffer(1)]],   \
                   uint2 group [[threadgroup_position_in_grid]],               \
                   uint thread_index [[thread_index_in_threadgroup]],          \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    draft_attention_reduce_body<Q_HEADS, ROWS>(queries, params, group,         \
                                               thread_index, lane);            \
  }

#define SPLASH_DRAFT_ATTENTION_REDUCE_PAIR(q, kv, suffix, kv_suffix)          \
  SPLASH_DRAFT_ATTENTION_REDUCE(draft_attention_bf16_reduce##suffix, q, SPLASH_DRAFT_QUERY_ROWS) \
  SPLASH_DRAFT_ATTENTION_REDUCE(draft_attention_bf16_reduce##suffix##_r16, q, SPLASH_DRAFT_LONG_QUERY_ROWS)
SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_ATTENTION_REDUCE_PAIR)
#undef SPLASH_DRAFT_ATTENTION_REDUCE_PAIR
