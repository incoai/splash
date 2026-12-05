#include "metal/abi/LatentIndex.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/latent_fp4.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;

// DeepSeek-V4.1's compressor and indexer (metal/abi/LatentIndex.h), as
// dev/tools/deepseek41_reference.py Forward.latents and Forward.select compute
// them: the compressor before its norm, the indexer's scores.

constant constexpr uint kThreads = LATENT_INDEX_THREADS;
constant constexpr uint kDim = LATENT_INDEX_DIM;
constant constexpr uint kMaxHeads = LATENT_INDEX_MAX_HEADS;

// A compressed group's latent, fp32: each value the sum of its `ratio` rows'
// values weighted by the softmax of their gate scores of that value, from
// bf16 projections or fp32 ones (BF16 weights project in fp32). A thread per
// group and value.
template <typename In>
inline void latent_compress_value(device const In *kv, device const In *gate, device float *out,
                                  constant LatentCompressParams &p, uint2 group, uint tid) {
  const uint g = group.x, d = group.y * kThreads + tid;
  if (g >= p.groups || d >= p.width) return;
  const ulong first = ulong(g) * p.ratio * p.width + d;
  float scores[LATENT_COMPRESS_MAX_RATIO];
  float peak = -numeric_limits<float>::infinity();
  for (uint i = 0; i < p.ratio; ++i) {
    scores[i] = float(gate[first + ulong(i) * p.width]);
    peak = max(peak, scores[i]);
  }
  float sum = 0.0f;
  for (uint i = 0; i < p.ratio; ++i) sum += scores[i] = exp(scores[i] - peak);
  float value = 0.0f;
  for (uint i = 0; i < p.ratio; ++i) value += float(kv[first + ulong(i) * p.width]) * (scores[i] / sum);
  out[ulong(g) * p.width + d] = value;
}
#define LATENT_COMPRESS_ENTRY(Name, In)                                                                          \
  kernel void Name(device const In *kv [[buffer(0)]], device const In *gate [[buffer(1)]],                      \
                   device float *out [[buffer(2)]], constant LatentCompressParams &p [[buffer(3)]],             \
                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
    latent_compress_value<In>(kv, gate, out, p, group, tid);                                                      \
  }
LATENT_COMPRESS_ENTRY(latent_compress_bf16, bfloat)
LATENT_COMPRESS_ENTRY(latent_compress_f32, float)
#undef LATENT_COMPRESS_ENTRY

// The indexer's score of each group a row reaches: the sum over its heads of
// the head's weight, scaled, times the ReLU of the head's query with the
// group's key; -inf for the groups it does not reach. A threadgroup scores
// LATENT_INDEX_THREADS groups of a row, a thread each, the row's queries and
// weights in threadgroup memory.
// Where a pass's index keys are: group g's the g-th of a pool, or the first
// values of the value at its place in a sequence's pages, the place of
// position (g + 1) * ratio - 1, through the sequence's page table.
struct PooledIndexKeys {
  using Source = device const bfloat *;
  using Handle = device const bfloat *;
  static Handle none() { return nullptr; }
  template <class Params>
  static Handle at(Source keys, constant Params &, uint g) { return keys + ulong(g) * kDim; }
  static bfloat4 load4(Handle key, uint d) { return *reinterpret_cast<device const bfloat4 *>(key + d); }
  static void load64(Handle key, threadgroup bfloat *dst, uint d_part) {
#pragma unroll
    for (uint i = 0u; i < 64u; i += 4u) {
      *reinterpret_cast<threadgroup bfloat4 *>(dst + i) =
          key ? *reinterpret_cast<device const bfloat4 *>(key + d_part + i) : bfloat4(bfloat(0.0f));
    }
  }
};
struct PagedIndexKeys {
  using Source = device const SplashKvPage *;
  using Handle = device const bfloat *;
  static Handle none() { return nullptr; }
  template <class Params>
  static Handle at(Source pages, constant Params &p, uint g) {
    const uint position = (g + 1) * p.ratio - 1;
    const SplashKvPage entry = pages[position / SplashKvPageTokens];
    const uint page = splash_kv_page_index(entry);
    // BF16 pages: a region's keys of every page, then their values.
    const ulong values = ulong(p.kv.extent_pages) * SplashKvPageTokens * LATENT_STORE_WIDTH * sizeof(bfloat);
    return reinterpret_cast<device const bfloat *>(splash_kv_extent(entry, page) + p.kv.offset + values) +
           splash_kv_value_index<1, LATENT_STORE_WIDTH, true>(page, 0, position % SplashKvPageTokens, 0);
  }
  static bfloat4 load4(Handle key, uint d) { return *reinterpret_cast<device const bfloat4 *>(key + d); }
  static void load64(Handle key, threadgroup bfloat *dst, uint d_part) {
#pragma unroll
    for (uint i = 0u; i < 64u; i += 4u) {
      *reinterpret_cast<threadgroup bfloat4 *>(dst + i) =
          key ? *reinterpret_cast<device const bfloat4 *>(key + d_part + i) : bfloat4(bfloat(0.0f));
    }
  }
};
// 无损打包 FP4 KV 页的索引键读取策略：从 V-slab[64..135] 读取 64B 半字节 + 8B bfloat 缩放（72B vs BF16 256B，3.56x 带宽缩减）。
struct PagedFp4IndexKeys {
  using Source = device const SplashKvPage *;
  using Handle = device const uchar *;
  static Handle none() { return nullptr; }
  template <class Params>
  static Handle at(Source pages, constant Params &p, uint g) {
    const uint position = (g + 1u) * p.ratio - 1u;
    const SplashKvPage entry = pages[position / SplashKvPageTokens];
    const uint page = splash_kv_page_index(entry);
    const ulong values = ulong(p.kv.extent_pages) * kLatentFp4PageDataBytes;
    return splash_kv_extent(entry, page) + p.kv.offset + values +
           ulong(page) * kLatentFp4PageDataBytes + ulong(position % SplashKvPageTokens) * kLatentFp4TokenBytes;
  }
  static bfloat4 load4(Handle v_ptr, uint d) {
    const float scale = float(reinterpret_cast<device const bfloat *>(v_ptr + kLatentFp4IndexScalesOffset)[d >> 5]);
    const uint byte_at = kLatentFp4IndexNibblesOffset + (d >> 1);
    return latent_fp4_unpack4_bf16(v_ptr[byte_at], v_ptr[byte_at + 1u], scale);
  }
  static void load64(Handle v_ptr, threadgroup bfloat *dst, uint d_part) {
    if (!v_ptr) {
#pragma unroll
      for (uint i = 0u; i < 64u; i += 4u) *reinterpret_cast<threadgroup bfloat4 *>(dst + i) = bfloat4(bfloat(0.0f));
      return;
    }
    const uint blk0 = d_part >> 5;
    const bfloat2 sc = *reinterpret_cast<device const bfloat2 *>(
        v_ptr + kLatentFp4IndexScalesOffset + blk0 * sizeof(bfloat));
    const float s0 = float(sc.x), s1 = float(sc.y);
    device const uint *nib_words =
        reinterpret_cast<device const uint *>(v_ptr + kLatentFp4IndexNibblesOffset + (d_part >> 1));
    const uint4 w0 = *reinterpret_cast<device const uint4 *>(nib_words);
    const uint4 w1 = *reinterpret_cast<device const uint4 *>(nib_words + 4u);
    latent_fp4_unpack8_to_tg_bf16(w0.x, s0, dst + 0u);
    latent_fp4_unpack8_to_tg_bf16(w0.y, s0, dst + 8u);
    latent_fp4_unpack8_to_tg_bf16(w0.z, s0, dst + 16u);
    latent_fp4_unpack8_to_tg_bf16(w0.w, s0, dst + 24u);
    latent_fp4_unpack8_to_tg_bf16(w1.x, s1, dst + 32u);
    latent_fp4_unpack8_to_tg_bf16(w1.y, s1, dst + 40u);
    latent_fp4_unpack8_to_tg_bf16(w1.z, s1, dst + 48u);
    latent_fp4_unpack8_to_tg_bf16(w1.w, s1, dst + 56u);
  }
};

template <class Keys>
inline void latent_index_row_scores(device const bfloat *q, device const float *weights,
                                    typename Keys::Source keys, device const uint *positions, device float *scores,
                                    constant LatentIndexParams &p, uint2 group, uint tid,
                                    threadgroup float *row_q, threadgroup float *row_weights) {
  const uint row = group.x;
  if (row >= p.rows) return;
  for (uint i = tid; i < p.heads * kDim; i += kThreads) row_q[i] = float(q[ulong(row) * p.heads * kDim + i]);
  for (uint h = tid; h < p.heads; h += kThreads) row_weights[h] = weights[ulong(row) * p.heads + h] * p.weight_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint g = group.y * kThreads + tid;
  if (g >= p.stride) return;
  const uint reachable = min(p.groups, (positions[row] + 1) / p.ratio);
  float score = -numeric_limits<float>::infinity();
  if (g < reachable) {
    typename Keys::Handle key = Keys::at(keys, p, g);
    float dots[kMaxHeads];
    for (uint h = 0; h < kMaxHeads; ++h) dots[h] = 0.0f;
    for (uint d = 0; d < kDim; d += 4) {
      const float4 k = float4(Keys::load4(key, d));
      for (uint h = 0; h < kMaxHeads; ++h)
        if (h < p.heads) dots[h] += dot(*reinterpret_cast<threadgroup const float4 *>(row_q + h * kDim + d), k);
    }
    score = 0.0f;
    for (uint h = 0; h < kMaxHeads; ++h)
      if (h < p.heads) score += max(dots[h], 0.0f) * row_weights[h];
  }
  scores[ulong(row) * p.stride + g] = score;
}
kernel void latent_index_scores(device const bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
                                device const bfloat *keys [[buffer(2)]], device const uint *positions [[buffer(3)]],
                                device float *scores [[buffer(4)]], constant LatentIndexParams &p [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float row_q[kMaxHeads * kDim];
  threadgroup float row_weights[kMaxHeads];
  latent_index_row_scores<PooledIndexKeys>(q, weights, keys, positions, scores, p, group, tid, row_q, row_weights);
}
kernel void latent_index_scores_paged(device const bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
                                      device const SplashKvPage *pages [[buffer(2)]],
                                      device const uint *positions [[buffer(3)]], device float *scores [[buffer(4)]],
                                      constant LatentIndexParams &p [[buffer(5)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float row_q[kMaxHeads * kDim];
  threadgroup float row_weights[kMaxHeads];
  latent_index_row_scores<PagedIndexKeys>(q, weights, pages, positions, scores, p, group, tid, row_q, row_weights);
}
// 功能：无损 FP4 分页 KV 标量索引器打分入口。
// 参数：q/weights/pages/positions/scores/p/group/tid 同 latent_index_scores_paged。
// 返回值：无。
kernel void latent_index_scores_paged_fp4(device const bfloat *q [[buffer(0)]],
                                          device const float *weights [[buffer(1)]],
                                          device const SplashKvPage *pages [[buffer(2)]],
                                          device const uint *positions [[buffer(3)]],
                                          device float *scores [[buffer(4)]],
                                          constant LatentIndexParams &p [[buffer(5)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float row_q[kMaxHeads * kDim];
  threadgroup float row_weights[kMaxHeads];
  latent_index_row_scores<PagedFp4IndexKeys>(q, weights, pages, positions, scores, p, group, tid, row_q, row_weights);
}

// Metal 4 NAX 索引器线程组共享内存（约 24.1 KiB）：64×128 BF16 键缓存（16 KiB）+ 32×64 FP32 临时点积（8 KiB）+ 32 头权重（128 B）。
struct LatentIndexNaxScratch {
  alignas(16) bfloat keys[LATENT_INDEX_NAX_GROUPS * LATENT_INDEX_DIM];
  alignas(16) float dots[LATENT_INDEX_NAX_HEADS * LATENT_INDEX_NAX_GROUPS];
  float weights[LATENT_INDEX_NAX_HEADS];
};

// 功能：使用 Metal 4 NAX matmul2d(32, 64, 128) 与多行共享键瓦片计算索引器分数，融合 ReLU 加权求和与因果掩码。
// 参数：q 查询矩阵 [rows][32][128]；weights 头权重 [rows][32]；keys 池化或分页压缩键；positions 行位置；
//      scores 输出分数 [rows][stride]；p 索引器参数；group/tid 线程组与线程索引；scratch 24 KiB 共享内存。
// 返回值：无（每个可达组的 ReLU 加权和写入 scores，不可达组写 -inf）。
template <class Keys>
inline void latent_index_scores_nax_body(device bfloat *q, device const float *weights, typename Keys::Source keys,
                                         device const uint *positions, device float *scores,
                                         constant LatentIndexParams &p, uint2 group, uint tid,
                                         threadgroup LatentIndexNaxScratch &scratch) {
  using namespace mpp::tensor_ops;
  constexpr uint kNaxHeads = LATENT_INDEX_NAX_HEADS;
  constexpr uint kNaxGroups = LATENT_INDEX_NAX_GROUPS;
  constexpr uint kNaxRows = LATENT_INDEX_NAX_ROWS;
  constexpr uint kNaxThreads = LATENT_INDEX_NAX_THREADS;
  static_assert(kNaxHeads == 32u && kNaxGroups == 64u && kDim == 128u && kNaxThreads == 128u,
                "Metal 4 NAX 索引器分块常量必须匹配 32x64x128 瓦片");

  const uint row0 = group.x * kNaxRows;
  const uint first_g = group.y * kNaxGroups;
  if (row0 >= p.rows || first_g >= p.stride || p.heads != kNaxHeads) return;
  const uint row_end = min(row0 + kNaxRows, p.rows);
  const float neg_inf = -numeric_limits<float>::infinity();

  // 先统计本行块的最大可达组号，因果上三角完全不可达块直接写 -inf 并跳过全部键读取与 NAX 计算。
  uint max_reachable = 0u;
  for (uint r = row0; r < row_end; ++r) max_reachable = max(max_reachable, min(p.groups, (positions[r] + 1u) / p.ratio));
  if (first_g >= max_reachable) {
    if (tid < kNaxGroups && first_g + tid < p.stride) {
      for (uint r = row0; r < row_end; ++r) scores[ulong(r) * p.stride + first_g + tid] = neg_inf;
    }
    return;
  }

  // 128 线程协作一次性加载 64×128 BF16 键瓦片（2 线程/组，每线程 64 维；FP4 路径直接流式解压 72B/键），复用于全部行查询。
  const uint key_idx = tid / 2u;
  const uint d_part = (tid % 2u) * 64u;
  const uint g_abs = first_g + key_idx;
  typename Keys::Handle key_ptr = g_abs < max_reachable ? Keys::at(keys, p, g_abs) : Keys::none();
  Keys::load64(key_ptr, scratch.keys + key_idx * kDim + d_part, d_part);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> kt(
      scratch.keys, dextents<int, 2>{int(kDim), int(kNaxGroups)}, array<int, 2>{1, int(kDim)});
  auto k0 = kt.template slice<kDim, kNaxGroups>(0, 0);
  tensor<threadgroup float, dextents<int, 2>, tensor_inline> st(
      scratch.dots, dextents<int, 2>{int(kNaxGroups), int(kNaxHeads)}, array<int, 2>{1, int(kNaxGroups)});

  constexpr auto desc_mul = matmul2d_descriptor(kNaxHeads, kNaxGroups, kDim, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc_mul, execution_simdgroups<kNaxThreads / 32u>> op_mul;

  for (uint r = row0; r < row_end; ++r) {
    const uint reachable = min(p.groups, (positions[r] + 1u) / p.ratio);
    if (first_g >= reachable) {
      if (tid < kNaxGroups && first_g + tid < p.stride) scores[ulong(r) * p.stride + first_g + tid] = neg_inf;
      continue;
    }
    if (tid < kNaxHeads) scratch.weights[tid] = weights[ulong(r) * kNaxHeads + tid] * p.weight_scale;
    device bfloat *row_q = q + ulong(r) * kNaxHeads * kDim;
    auto qt = tensor(row_q, dextents<int, 2>{int(kDim), int(kNaxHeads)}, array<int, 2>{1, int(kDim)});
    auto q0 = qt.template slice<kDim, kNaxHeads>(0, 0);
    auto acc = op_mul.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    op_mul.run(q0, k0, acc);
    acc.store(st);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Preserve head-order rounding so near-tied groups keep their previous ranking.
    const uint g = first_g + tid;
    if (tid < kNaxGroups && g < p.stride) {
      if (g < reachable) {
        float sum = 0.0f;
#pragma unroll
        for (uint h = 0u; h < kNaxHeads; ++h)
          sum = fma(max(scratch.dots[h * kNaxGroups + tid], 0.0f), scratch.weights[h], sum);
        scores[ulong(r) * p.stride + g] = sum;
      } else {
        scores[ulong(r) * p.stride + g] = neg_inf;
      }
    }
    if (r + 1u < row_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 功能：Metal 4 NAX 池化键索引器打分入口。
// 参数：q/weights/keys/positions/scores/p/group/tid 见 latent_index_scores_nax_body。
// 返回值：无。
kernel void latent_index_scores_nax(device bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
                                    device const bfloat *keys [[buffer(2)]], device const uint *positions [[buffer(3)]],
                                    device float *scores [[buffer(4)]], constant LatentIndexParams &p [[buffer(5)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentIndexNaxScratch scratch;
  latent_index_scores_nax_body<PooledIndexKeys>(q, weights, keys, positions, scores, p, group, tid, scratch);
}

// 功能：Metal 4 NAX 分页 KV 键索引器打分入口。
// 参数：q/weights/pages/positions/scores/p/group/tid 见 latent_index_scores_nax_body。
// 返回值：无。
kernel void latent_index_scores_nax_paged(device bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
                                          device const SplashKvPage *pages [[buffer(2)]],
                                          device const uint *positions [[buffer(3)]],
                                          device float *scores [[buffer(4)]], constant LatentIndexParams &p [[buffer(5)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentIndexNaxScratch scratch;
  latent_index_scores_nax_body<PagedIndexKeys>(q, weights, pages, positions, scores, p, group, tid, scratch);
}

// 功能：Metal 4 NAX 无损 FP4 分页 KV 键索引器打分入口。
// 参数：q/weights/pages/positions/scores/p/group/tid 见 latent_index_scores_nax_body。
// 返回值：无。
kernel void latent_index_scores_nax_paged_fp4(device bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
                                              device const SplashKvPage *pages [[buffer(2)]],
                                              device const uint *positions [[buffer(3)]],
                                              device float *scores [[buffer(4)]],
                                              constant LatentIndexParams &p [[buffer(5)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentIndexNaxScratch scratch;
  latent_index_scores_nax_body<PagedFp4IndexKeys>(q, weights, pages, positions, scores, p, group, tid, scratch);
}

// Reuse the 16 KiB key tile for the dot products, head weights, and valid-key flags after matmul.
union LatentIndexKeptNaxScratch {
  alignas(16) bfloat keys[LATENT_INDEX_NAX_GROUPS * LATENT_INDEX_DIM];
  struct {
    alignas(16) float dots[LATENT_INDEX_NAX_HEADS * LATENT_INDEX_NAX_GROUPS];
    float weights[LATENT_INDEX_NAX_HEADS];
    uchar valid[LATENT_INDEX_NAX_GROUPS];
  } post;
};
static_assert(sizeof(LatentIndexKeptNaxScratch) == 16u * 1024u, "kept index scratch must fit in 16 KiB");

// 功能：仅针对候选块列表 kept 命中的压缩组执行 Metal 4 NAX 32×64×128 索引器打分，直接输出紧凑分数行以跳过 addMask 与全量扫描。
// 参数：q 查询矩阵 [rows][32][128]；weights 头权重 [rows][32]；keys 池化或分页键源；positions 行位置 [rows]；
//      kept 升序候选块列表 [rows][kept_stride]；scores 紧凑输出 [rows][score_stride]；p 候选打分参数；
//      group=(row, tile) 线程组索引；tid 线程索引；scratch 16.0 KiB 复用共享内存。
// 返回值：无（结果写入 scores，空块与不可达组写 -inf）。
template <class Keys>
inline void latent_index_scores_kept_nax_body(device bfloat *q, device const float *weights, typename Keys::Source keys,
                                              device const uint *positions, device const uint *kept,
                                              device float *scores, constant LatentIndexKeptParams &p, uint2 group,
                                              uint tid, threadgroup LatentIndexKeptNaxScratch &scratch) {
  using namespace mpp::tensor_ops;
  constexpr uint kNaxHeads = LATENT_INDEX_NAX_HEADS;
  constexpr uint kNaxGroups = LATENT_INDEX_NAX_GROUPS;
  constexpr uint kNaxThreads = LATENT_INDEX_NAX_THREADS;
  static_assert(kNaxHeads == 32u && kNaxGroups == 64u && kDim == 128u && kNaxThreads == 128u,
                "Metal 4 NAX 候选块索引器分块常量必须匹配 32x64x128 瓦片");

  const uint row = group.x;
  const uint c0 = group.y * kNaxGroups;
  if (row >= p.rows || c0 >= p.score_stride || p.heads != kNaxHeads) return;
  const float neg_inf = -numeric_limits<float>::infinity();
  device const uint *row_kept = kept + ulong(row) * p.kept_stride;

  // kept 升序排列且尾部填 LATENT_INDEX_NONE：若本瓦片首个候选槽位已为空，则整片全空，直接写 -inf 跳过读取与 NAX。
  const uint first_slot = c0 / p.block;
  if (first_slot >= p.kept_stride || row_kept[first_slot] == LATENT_INDEX_NONE) {
    if (tid < kNaxGroups && c0 + tid < p.score_stride) scores[ulong(row) * p.score_stride + c0 + tid] = neg_inf;
    return;
  }

  const uint reachable = min(p.groups, (positions[row] + 1u) / p.ratio);
  const uint key_idx = tid >> 1;
  const uint d_part = (tid & 1u) * 64u;
  const uint c = c0 + key_idx;
  const uint k_slot = c / p.block;
  const uint in_block = c % p.block;
  const uint blk = (c < p.score_stride && k_slot < p.kept_stride) ? row_kept[k_slot] : LATENT_INDEX_NONE;
  const uint g_abs = blk != LATENT_INDEX_NONE ? (blk * p.block + in_block) : LATENT_INDEX_NONE;
  const bool is_valid = (blk != LATENT_INDEX_NONE) && (g_abs < reachable);
  const float my_weight = tid < kNaxHeads ? weights[ulong(row) * kNaxHeads + tid] * p.weight_scale : 0.0f;

  typename Keys::Handle key_ptr = is_valid ? Keys::at(keys, p, g_abs) : Keys::none();
  Keys::load64(key_ptr, scratch.keys + key_idx * kDim + d_part, d_part);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> kt(
      scratch.keys, dextents<int, 2>{int(kDim), int(kNaxGroups)}, array<int, 2>{1, int(kDim)});
  auto k0 = kt.template slice<kDim, kNaxGroups>(0, 0);
  tensor<threadgroup float, dextents<int, 2>, tensor_inline> st(
      scratch.post.dots, dextents<int, 2>{int(kNaxGroups), int(kNaxHeads)}, array<int, 2>{1, int(kNaxGroups)});

  constexpr auto desc_mul = matmul2d_descriptor(kNaxHeads, kNaxGroups, kDim, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc_mul, execution_simdgroups<kNaxThreads / 32u>> op_mul;

  device bfloat *row_q = q + ulong(row) * kNaxHeads * kDim;
  auto qt = tensor(row_q, dextents<int, 2>{int(kDim), int(kNaxHeads)}, array<int, 2>{1, int(kDim)});
  auto q0 = qt.template slice<kDim, kNaxHeads>(0, 0);
  auto acc = op_mul.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  op_mul.run(q0, k0, acc);
  // All SIMD groups must finish reading the key tile before reusing its storage.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  acc.store(st);
  if (tid < kNaxHeads) scratch.post.weights[tid] = my_weight;
  if ((tid & 1u) == 0u) scratch.post.valid[key_idx] = is_valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint scoreSlot = c0 + tid;
  if (tid < kNaxGroups && scoreSlot < p.score_stride) {
    if (scratch.post.valid[tid]) {
      float sum = 0.0f;
#pragma unroll
      for (uint h = 0u; h < kNaxHeads; ++h)
        sum = fma(max(scratch.post.dots[h * kNaxGroups + tid], 0.0f), scratch.post.weights[h], sum);
      scores[ulong(row) * p.score_stride + scoreSlot] = sum;
    } else {
      scores[ulong(row) * p.score_stride + scoreSlot] = neg_inf;
    }
  }
}

// 功能：Metal 4 NAX 池化键候选块直算打分入口。
// 参数：q/weights/keys/positions/kept/scores/p/group/tid 见 latent_index_scores_kept_nax_body。
// 返回值：无。
kernel void latent_index_scores_kept_nax(device bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
                                         device const bfloat *keys [[buffer(2)]],
                                         device const uint *positions [[buffer(3)]],
                                         device const uint *kept [[buffer(4)]], device float *scores [[buffer(5)]],
                                         constant LatentIndexKeptParams &p [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentIndexKeptNaxScratch scratch;
  latent_index_scores_kept_nax_body<PooledIndexKeys>(q, weights, keys, positions, kept, scores, p, group, tid, scratch);
}

// 功能：Metal 4 NAX 分页 KV 键候选块直算打分入口。
// 参数：q/weights/pages/positions/kept/scores/p/group/tid 见 latent_index_scores_kept_nax_body。
// 返回值：无。
kernel void latent_index_scores_kept_nax_paged(device bfloat *q [[buffer(0)]], device const float *weights [[buffer(1)]],
                                               device const SplashKvPage *pages [[buffer(2)]],
                                               device const uint *positions [[buffer(3)]],
                                               device const uint *kept [[buffer(4)]], device float *scores [[buffer(5)]],
                                               constant LatentIndexKeptParams &p [[buffer(6)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentIndexKeptNaxScratch scratch;
  latent_index_scores_kept_nax_body<PagedIndexKeys>(q, weights, pages, positions, kept, scores, p, group, tid, scratch);
}

// 功能：Metal 4 NAX 无损 FP4 分页 KV 键候选块直算打分入口。
// 参数：q/weights/pages/positions/kept/scores/p/group/tid 见 latent_index_scores_kept_nax_body。
// 返回值：无。
kernel void latent_index_scores_kept_nax_paged_fp4(device bfloat *q [[buffer(0)]],
                                                   device const float *weights [[buffer(1)]],
                                                   device const SplashKvPage *pages [[buffer(2)]],
                                                   device const uint *positions [[buffer(3)]],
                                                   device const uint *kept [[buffer(4)]],
                                                   device float *scores [[buffer(5)]],
                                                   constant LatentIndexKeptParams &p [[buffer(6)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentIndexKeptNaxScratch scratch;
  latent_index_scores_kept_nax_body<PagedFp4IndexKeys>(q, weights, pages, positions, kept, scores, p, group, tid,
                                                       scratch);
}

// 功能：将候选块紧凑空间 top-K 选中下标原地映射回全局压缩组号（保持升序与平局顺序严格一致）。
// 参数：selected 原地输入/输出 [rows][out_stride]；kept 候选块列表 [rows][kept_stride]；p 映射参数；group/tid 线程坐标。
// 返回值：无。
kernel void latent_index_remap_kept(device uint *selected [[buffer(0)]], device const uint *kept [[buffer(1)]],
                                    constant LatentRemapKeptParams &p [[buffer(2)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, j = group.y * kThreads + tid;
  if (row >= p.rows || j >= p.k) return;
  const ulong at = ulong(row) * p.out_stride + j;
  const uint c = selected[at];
  if (c == LATENT_INDEX_NONE) return;
  const uint blk = kept[ulong(row) * p.kept_stride + c / p.block];
  selected[at] = blk * p.block + (c % p.block);
}

// A KV source's compressed groups into a sequence's pages (LatentStoreParams):
// a threadgroup per group, each thread four values of its latent and one of
// its index key.
kernel void latent_index_store(device const bfloat *latents [[buffer(0)]], device const bfloat *index_keys [[buffer(1)]],
                               device const SplashKvPage *pages [[buffer(2)]],
                               constant LatentStoreParams &p [[buffer(3)]],
                               uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (i >= p.groups) return;
  const uint position = (p.first + i + 1) * p.ratio - 1;
  const SplashKvPage entry = pages[position / SplashKvPageTokens];
  const uint page = splash_kv_page_index(entry), token = position % SplashKvPageTokens;
  device uchar *region = splash_kv_extent(entry, page) + p.kv.offset;
  const ulong values = ulong(p.kv.extent_pages) * SplashKvPageTokens * LATENT_STORE_WIDTH * sizeof(bfloat);
  device bfloat *key = reinterpret_cast<device bfloat *>(region) +
                       splash_kv_key_index<1, LATENT_STORE_WIDTH>(page, 0, token, 0);
  device bfloat *value = reinterpret_cast<device bfloat *>(region + values) +
                         splash_kv_value_index<1, LATENT_STORE_WIDTH, true>(page, 0, token, 0);
  const uint d = tid * 4;
  if (d < LATENT_STORE_WIDTH)
    *reinterpret_cast<device bfloat4 *>(key + d) =
        *reinterpret_cast<device const bfloat4 *>(latents + ulong(i) * LATENT_STORE_WIDTH + d);
  if (tid < kDim) value[tid] = index_keys[ulong(i) * kDim + tid];
}

// 功能：将已 FP4 舍入的 BF16 压缩隐向量（512 维，每 16 维 E4M3 缩放）与索引键（128 维，每 32 维 2 的幂缩放）
//      无损打包写入 64 KiB FP4 KV 页（单 token 占 K-slab 256B + V-slab 256B），含亚正规底界逐比特校验。
// 参数：latents 压缩隐向量 [groups][512]；index_keys 索引键 [groups][128]；pages 页表；p 写入参数；i/tid/lane/sg 线程坐标。
// 返回值：无。
kernel void latent_index_store_fp4(device const bfloat *latents [[buffer(0)]],
                                   device const bfloat *index_keys [[buffer(1)]],
                                   device const SplashKvPage *pages [[buffer(2)]],
                                   constant LatentStoreParams &p [[buffer(3)]],
                                   uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
  if (i >= p.groups || tid >= 128u) return;
  const uint position = (p.first + i + 1u) * p.ratio - 1u;
  const SplashKvPage entry = pages[position / SplashKvPageTokens];
  const uint page = splash_kv_page_index(entry), token = position % SplashKvPageTokens;
  device uchar *region = splash_kv_extent(entry, page) + p.kv.offset;
  const ulong values_off = ulong(p.kv.extent_pages) * kLatentFp4PageDataBytes;
  const ulong tok_off = ulong(page) * kLatentFp4PageDataBytes + ulong(token) * kLatentFp4TokenBytes;
  device uchar *k_dst = region + tok_off;
  device uchar *v_dst = region + values_off + tok_off;

  // 1) 压缩隐向量（512 维 = 32 块 × 16 维）：每 4 线程在同 simdgroup 内协作规约 16 维块。
  const uint blk = tid >> 2;
  const uint sub = tid & 3u;
  const uint d = tid * 4u;
  const bfloat4 xb = *reinterpret_cast<device const bfloat4 *>(latents + ulong(i) * LATENT_STORE_WIDTH + d);
  const float4 xf = float4(xb);
  float amax = max(max(fabs(xf.x), fabs(xf.y)), max(fabs(xf.z), fabs(xf.w)));
  amax = max(amax, simd_shuffle_xor(amax, 1u));
  amax = max(amax, simd_shuffle_xor(amax, 2u));
  float s = 0.0f;
  if (amax > 0.0f) {
    s = (amax <= 6.0f * 0x1p-9f) ? 0x1p-9f : precise::divide(amax, 6.0f);
    // 亚正规 E4M3 阶梯（s_orig ∈ {2,3}*2^-9）可能出现 q_max=4.0：逐比特校验 16 维全块，必要时退回 amax/4。
    if (amax <= 12.0f * 0x1p-9f) {
      const float s_try = float(bfloat(s));
      bool ok = true;
      for (uint j = 0u; j < 4u; ++j) {
        const uchar c = latent_fp4_encode(precise::divide(xf[j], s_try));
        if (as_type<ushort>(bfloat(kLatentFp4Lut[c] * s_try)) != as_type<ushort>(xb[j])) ok = false;
      }
      uint bad = ok ? 0u : 1u;
      bad |= simd_shuffle_xor(bad, 1u);
      bad |= simd_shuffle_xor(bad, 2u);
      if (bad != 0u) s = amax * 0.25f;
    }
  }
  const bfloat s_bf = bfloat(s);
  const float s_val = float(s_bf);
  const uchar c0 = latent_fp4_encode(s_val > 0.0f ? precise::divide(xf.x, s_val) : xf.x);
  const uchar c1 = latent_fp4_encode(s_val > 0.0f ? precise::divide(xf.y, s_val) : xf.y);
  const uchar c2 = latent_fp4_encode(s_val > 0.0f ? precise::divide(xf.z, s_val) : xf.z);
  const uchar c3 = latent_fp4_encode(s_val > 0.0f ? precise::divide(xf.w, s_val) : xf.w);
  k_dst[tid * 2u + 0u] = uchar(c0 | (c1 << 4));
  k_dst[tid * 2u + 1u] = uchar(c2 | (c3 << 4));
  if (sub == 0u) reinterpret_cast<device bfloat *>(v_dst + kLatentFp4LatentScalesOffset)[blk] = s_bf;

  // 2) 索引键（128 维 = 4 块 × 32 维）：每 simdgroup 对应 1 个 32 维块，恢复精确 2 的幂缩放因子。
  const bfloat ib = index_keys[ulong(i) * kDim + tid];
  const float iv = float(ib);
  const float iamax = simd_max(fabs(iv));
  float is = 0.0f;
  if (iamax > 0.0f) {
    if (iamax <= 6.0f * 0x1p-126f) {
      is = 0x1p-126f;
    } else if ((as_type<uint>(iamax) & 0x7FFFFFu) == 0u) {
      is = iamax * 0.25f;
    } else {
      is = precise::divide(iamax, 6.0f);
    }
  }
  const bfloat is_bf = bfloat(is);
  const float is_val = float(is_bf);
  const uchar ic = latent_fp4_encode(is_val > 0.0f ? precise::divide(iv, is_val) : iv);
  const uchar ic_hi = simd_shuffle_xor(ic, 1u);
  if ((lane & 1u) == 0u) v_dst[kLatentFp4IndexNibblesOffset + (tid >> 1)] = uchar(ic | (ic_hi << 4));
  if (lane == 0u) reinterpret_cast<device bfloat *>(v_dst + kLatentFp4IndexScalesOffset)[sg] = is_bf;
}

// A score's key in the order of the scores: its bits, the sign flipped for a
// positive score and all of them for a negative one.
inline uint latent_score_key(float score) {
  const uint bits = as_type<uint>(score);
  return bits ^ ((bits >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

constant constexpr uint kSelectThreads = LATENT_INDEX_SELECT_THREADS;
constant constexpr uint kSelectSimdgroups = kSelectThreads / 32;

// The exclusive prefix sum of each thread's `value` over the threadgroup, and
// the total in `total`.
inline uint latent_select_scan(uint value, threadgroup uint *partials, uint lane, uint sg, thread uint &total) {
  const uint before = simd_prefix_exclusive_sum(value);
  if (lane == 31) partials[sg] = before + value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const uint sums = lane < kSelectSimdgroups ? partials[lane] : 0u;
    const uint prefix = simd_prefix_exclusive_sum(sums);
    if (lane < kSelectSimdgroups) partials[kSelectSimdgroups + lane] = prefix;
    if (lane == kSelectSimdgroups - 1) partials[2 * kSelectSimdgroups] = prefix + sums;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = partials[2 * kSelectSimdgroups];
  const uint result = partials[kSelectSimdgroups + sg] + before;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return result;
}

// 功能：256 线程单遍寄存器驻留（count <= 4096）+ 并行 256 桶后缀和的 Top-K 索引选择核（与原 1024 线程 6 遍核逐比特完全一致）。
//      - count <= 4096（覆盖全部 19 层候选块直算及 <=8K 上下文）：每线程仅 1 次 float4 合并读入寄存器（16 元素/线程），
//        4 轮基数选择与最终升序压实全在寄存器内完成，消除 5 遍重复 DRAM 扫描与 1024 线程原子争抢；
//      - count > 4096：将活跃计数融合进首轮 8 位直方图（减免 1 遍 DRAM 读），全路径采用 float4 向量化读取与 O(1) 并行桶扫描。
// 参数：scores 行分数 [rows][stride]；selected 升序选中索引 [rows][out_stride]；p 选择参数；row/tid/lane/sg 线程坐标。
// 返回值：无（不足 k 项尾部填 LATENT_INDEX_NONE）。
kernel void latent_index_select(device const float *scores [[buffer(0)]],
                                device uint *selected [[buffer(1)]],
                                constant LatentSelectParams &p [[buffer(2)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(kSelectThreads == 256u, "latent_index_select 要求 256 线程以支持并行 256 桶扫描");
  threadgroup atomic_uint histogram[256];
  threadgroup uint partials[2 * kSelectSimdgroups + 1];
  threadgroup uint state[3];
  if (row >= p.rows) return;
  device const float *line = scores + ulong(row) * p.stride;
  device uint *out = selected + ulong(row) * p.out_stride;
  const float none = -numeric_limits<float>::infinity();
  const bool aligned4 = (p.stride & 3u) == 0u;

  // 并行 256 桶降序后缀和辅助：每线程负责 bin = 255 - tid，定位 remaining 落点并顺手清零 histogram 供下轮零屏障复用。
  const auto find_radix_bin = [&](uint shift, uint prefix_cur, uint mask_cur, uint rem_cur,
                                  thread uint &next_prefix, thread uint &next_mask, thread uint &next_rem) {
    const uint bin = 255u - tid;
    const uint n = atomic_load_explicit(&histogram[bin], memory_order_relaxed);
    atomic_store_explicit(&histogram[bin], 0u, memory_order_relaxed);
    uint total_bins;
    const uint above = latent_select_scan(n, partials, lane, sg, total_bins);
    if (above < rem_cur && above + n >= rem_cur) {
      state[0] = prefix_cur | (bin << shift);
      state[1] = mask_cur | (0xFFu << shift);
      state[2] = rem_cur - above;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    next_prefix = state[0];
    next_mask = state[1];
    next_rem = state[2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 快路径（count <= 4096）：仅读 1 遍 DRAM 至线程寄存器（4 块 × 4 连续元素），后续所有轮次零 DRAM 读取。
  if (p.count <= 4096u) {
    uint keys[4][4];
    uchar alive_masks[4];
    uint live = 0u;
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      const uint base = c * 1024u + tid * 4u;
      uchar am = 0u;
      if (aligned4 && base + 4u <= p.count) {
        const float4 sv = *reinterpret_cast<device const float4 *>(line + base);
        if (sv.x > none) { const uint k = latent_score_key(sv.x); keys[c][0] = k; am |= 1u; ++live; atomic_fetch_add_explicit(&histogram[k >> 24], 1u, memory_order_relaxed); }
        if (sv.y > none) { const uint k = latent_score_key(sv.y); keys[c][1] = k; am |= 2u; ++live; atomic_fetch_add_explicit(&histogram[k >> 24], 1u, memory_order_relaxed); }
        if (sv.z > none) { const uint k = latent_score_key(sv.z); keys[c][2] = k; am |= 4u; ++live; atomic_fetch_add_explicit(&histogram[k >> 24], 1u, memory_order_relaxed); }
        if (sv.w > none) { const uint k = latent_score_key(sv.w); keys[c][3] = k; am |= 8u; ++live; atomic_fetch_add_explicit(&histogram[k >> 24], 1u, memory_order_relaxed); }
      } else if (base < p.count) {
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          if (base + j < p.count) {
            const float s = line[base + j];
            if (s > none) {
              const uint k = latent_score_key(s);
              keys[c][j] = k;
              am |= uchar(1u << j);
              ++live;
              atomic_fetch_add_explicit(&histogram[k >> 24], 1u, memory_order_relaxed);
            }
          }
        }
      }
      alive_masks[c] = am;
    }
    uint total;
    latent_select_scan(live, partials, lane, sg, total);
    const bool all = total <= p.k;
    uint prefix = 0u, mask = 0u, remaining = p.k;
    if (!all) {
      find_radix_bin(24u, prefix, mask, remaining, prefix, mask, remaining);
      for (int shift = 16; shift >= 0; shift -= 8) {
#pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
          const uchar am = alive_masks[c];
          if (!am) continue;
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            if ((am & (1u << j)) && ((keys[c][j] & mask) == prefix))
              atomic_fetch_add_explicit(&histogram[(keys[c][j] >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        find_radix_bin(uint(shift), prefix, mask, remaining, prefix, mask, remaining);
      }
    }
    // 升序压实写出（每块 1024 连续元素，每线程 4 个严格相邻升序元素）。
    uint ties = 0u, written = 0u;
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      const uint base = c * 1024u + tid * 4u;
      if (c * 1024u >= p.count) break;
      const uchar am = alive_masks[c];
      uchar take_mask = 0u;
      if (all) {
        take_mask = am;
      } else {
        uchar eq_mask = 0u;
        uint eq_cnt = 0u;
        if (am) {
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            if ((am & (1u << j)) && keys[c][j] == prefix) {
              eq_mask |= uchar(1u << j);
              ++eq_cnt;
            }
          }
        }
        uint chunk_ties;
        const uint tie_base = ties + latent_select_scan(eq_cnt, partials, lane, sg, chunk_ties);
        if (am) {
          uint seen_eq = 0u;
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            if (!(am & (1u << j))) continue;
            const bool is_eq = (eq_mask & (1u << j)) != 0u;
            const uint rank = tie_base + seen_eq;
            if (is_eq) ++seen_eq;
            if (keys[c][j] > prefix || (is_eq && rank < remaining)) take_mask |= uchar(1u << j);
          }
        }
        ties += chunk_ties;
      }
      const uint take_cnt = uint(popcount(take_mask));
      uint chunk_taken;
      uint at = written + latent_select_scan(take_cnt, partials, lane, sg, chunk_taken);
      if (take_mask) {
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          if (take_mask & (1u << j)) {
            if (at < p.k) out[at] = base + j;
            ++at;
          }
        }
      }
      written += chunk_taken;
    }
    for (uint at = min(written, p.k) + tid; at < p.k; at += kSelectThreads) out[at] = LATENT_INDEX_NONE;
    return;
  }

  // 通用大表路径（count > 4096，如 16K..64K 全量索引）：融合 live 统计与首轮高 8 位直方图 + float4 向量化扫描。
  uint live = 0u;
  for (uint first = 0u; first < p.count; first += 1024u) {
    const uint base = first + tid * 4u;
    if (aligned4 && base + 4u <= p.count) {
      const float4 sv = *reinterpret_cast<device const float4 *>(line + base);
      if (sv.x > none) { ++live; atomic_fetch_add_explicit(&histogram[latent_score_key(sv.x) >> 24], 1u, memory_order_relaxed); }
      if (sv.y > none) { ++live; atomic_fetch_add_explicit(&histogram[latent_score_key(sv.y) >> 24], 1u, memory_order_relaxed); }
      if (sv.z > none) { ++live; atomic_fetch_add_explicit(&histogram[latent_score_key(sv.z) >> 24], 1u, memory_order_relaxed); }
      if (sv.w > none) { ++live; atomic_fetch_add_explicit(&histogram[latent_score_key(sv.w) >> 24], 1u, memory_order_relaxed); }
    } else if (base < p.count) {
      for (uint j = 0u; j < 4u && base + j < p.count; ++j) {
        const float s = line[base + j];
        if (s > none) { ++live; atomic_fetch_add_explicit(&histogram[latent_score_key(s) >> 24], 1u, memory_order_relaxed); }
      }
    }
  }
  uint total;
  latent_select_scan(live, partials, lane, sg, total);
  const bool all = total <= p.k;
  uint prefix = 0u, mask = 0u, remaining = p.k;
  if (!all) {
    find_radix_bin(24u, prefix, mask, remaining, prefix, mask, remaining);
    for (int shift = 16; shift >= 0; shift -= 8) {
      for (uint first = 0u; first < p.count; first += 1024u) {
        const uint base = first + tid * 4u;
        if (aligned4 && base + 4u <= p.count) {
          const float4 sv = *reinterpret_cast<device const float4 *>(line + base);
          if (sv.x > none) { const uint k = latent_score_key(sv.x); if ((k & mask) == prefix) atomic_fetch_add_explicit(&histogram[(k >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed); }
          if (sv.y > none) { const uint k = latent_score_key(sv.y); if ((k & mask) == prefix) atomic_fetch_add_explicit(&histogram[(k >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed); }
          if (sv.z > none) { const uint k = latent_score_key(sv.z); if ((k & mask) == prefix) atomic_fetch_add_explicit(&histogram[(k >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed); }
          if (sv.w > none) { const uint k = latent_score_key(sv.w); if ((k & mask) == prefix) atomic_fetch_add_explicit(&histogram[(k >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed); }
        } else if (base < p.count) {
          for (uint j = 0u; j < 4u && base + j < p.count; ++j) {
            const float s = line[base + j];
            if (s > none) {
              const uint k = latent_score_key(s);
              if ((k & mask) == prefix) atomic_fetch_add_explicit(&histogram[(k >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      find_radix_bin(uint(shift), prefix, mask, remaining, prefix, mask, remaining);
    }
  }
  uint ties = 0u, written = 0u;
  for (uint first = 0u; first < p.count; first += 1024u) {
    const uint base = first + tid * 4u;
    uint k4[4];
    uchar am = 0u;
    if (aligned4 && base + 4u <= p.count) {
      const float4 sv = *reinterpret_cast<device const float4 *>(line + base);
      if (sv.x > none) { k4[0] = latent_score_key(sv.x); am |= 1u; }
      if (sv.y > none) { k4[1] = latent_score_key(sv.y); am |= 2u; }
      if (sv.z > none) { k4[2] = latent_score_key(sv.z); am |= 4u; }
      if (sv.w > none) { k4[3] = latent_score_key(sv.w); am |= 8u; }
    } else if (base < p.count) {
      for (uint j = 0u; j < 4u && base + j < p.count; ++j) {
        const float s = line[base + j];
        if (s > none) { k4[j] = latent_score_key(s); am |= uchar(1u << j); }
      }
    }
    uchar take_mask = 0u;
    if (all) {
      take_mask = am;
    } else {
      uchar eq_mask = 0u;
      uint eq_cnt = 0u;
      if (am) {
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          if ((am & (1u << j)) && k4[j] == prefix) {
            eq_mask |= uchar(1u << j);
            ++eq_cnt;
          }
        }
      }
      uint chunk_ties;
      const uint tie_base = ties + latent_select_scan(eq_cnt, partials, lane, sg, chunk_ties);
      if (am) {
        uint seen_eq = 0u;
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          if (!(am & (1u << j))) continue;
          const bool is_eq = (eq_mask & (1u << j)) != 0u;
          const uint rank = tie_base + seen_eq;
          if (is_eq) ++seen_eq;
          if (k4[j] > prefix || (is_eq && rank < remaining)) take_mask |= uchar(1u << j);
        }
      }
      ties += chunk_ties;
    }
    const uint take_cnt = uint(popcount(take_mask));
    uint chunk_taken;
    uint at = written + latent_select_scan(take_cnt, partials, lane, sg, chunk_taken);
    if (take_mask) {
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        if (take_mask & (1u << j)) {
          if (at < p.k) out[at] = base + j;
          ++at;
        }
      }
    }
    written += chunk_taken;
  }
  for (uint at = min(written, p.k) + tid; at < p.k; at += kSelectThreads) out[at] = LATENT_INDEX_NONE;
}

// Each row's block scores: the highest score of each block of `block` groups,
// -inf past the groups the row reaches, and +inf for the block of the last
// group it reaches. A thread per row and block.
kernel void latent_index_blocks(device const float *scores [[buffer(0)]],
                                device const uint *positions [[buffer(1)]],
                                device float *blocks [[buffer(2)]],
                                constant LatentBlockParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, b = group.y * kThreads + tid;
  if (row >= p.rows || b >= p.blocks) return;
  const uint reachable = min(p.groups, (positions[row] + 1) / p.ratio);
  float best = -numeric_limits<float>::infinity();
  for (uint g = b * p.block; g < min(reachable, (b + 1) * p.block); ++g)
    best = max(best, scores[ulong(row) * p.stride + g]);
  if (reachable && b == (reachable - 1) / p.block) best = numeric_limits<float>::infinity();
  blocks[ulong(row) * p.blocks + b] = best;
}

// A later layer's scores in place, -inf outside the row's selected blocks
// (an ascending list, LATENT_INDEX_NONE after its last). A thread per row and
// group, which finds its block in the list by bisection.
kernel void latent_index_mask(device float *scores [[buffer(0)]],
                              device const uint *kept [[buffer(1)]],
                              constant LatentBlockParams &p [[buffer(2)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, g = group.y * kThreads + tid;
  if (row >= p.rows || g >= p.groups) return;
  device const uint *list = kept + ulong(row) * p.list_stride;
  const uint b = g / p.block;
  uint low = 0, high = p.list_stride;
  while (low < high) {
    const uint middle = (low + high) / 2;
    if (list[middle] < b) low = middle + 1;
    else high = middle;
  }
  if (low == p.list_stride || list[low] != b) scores[ulong(row) * p.stride + g] = -numeric_limits<float>::infinity();
}
