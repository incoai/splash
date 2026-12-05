#include "metal/abi/LatentAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/latent_fp4.h"
#include "metal/kernels/common/sgmatrix.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;

// Latent attention (metal/abi/LatentAttention.h, DeepSeek-V4.1's), as
// dev/tools/deepseek41_reference.py Forward.attention computes it: each head's scores
// over the row's keys, scaled; their softmax beside the head's sink logit,
// which takes its share of the denominator and no value; and the sum of the
// keys, each its own value, by those weights. Three passes: the scores of
// every head and key, their softmax in place, and the weighted sums, over
// parts of the keys added by a fourth when a pass splits them.

constant constexpr uint kDim = LATENT_ATTENTION_DIM;
constant constexpr uint kThreads = LATENT_ATTENTION_THREADS;
constant constexpr uint kKeyBlock = LATENT_ATTENTION_KEY_BLOCK;
constant constexpr uint kHeadBlock = LATENT_ATTENTION_HEAD_BLOCK;
constant constexpr uint kKeysPerSimdgroup = kKeyBlock / (kThreads / 32);

// The value of LATENT_INDEX_NONE (metal/abi/LatentIndex.h), which ends a
// row's selection.
constant constexpr uint kNoGroup = 0xFFFFFFFFu;

// Where a pass's compressed keys are: a pool of latents, a key its index-th,
// or a sequence's pages, a key the latent at the place of the position its
// index names, through the sequence's page table (abi/KvExtent.h).
// 通用 BF16 键加载辅助（供 PooledKeys 与 PagedKeys 复用，保持零额外开销）。
struct Bf16KeyOps {
  using Ref = device const bfloat *;
  static Ref none() { return nullptr; }
  static bfloat4 load4_bf16(Ref key, uint d) {
    return key ? *reinterpret_cast<device const bfloat4 *>(key + d) : bfloat4(bfloat(0.0f));
  }
  static void load64_bf16(Ref key, threadgroup bfloat *dst, uint offset) {
#pragma unroll
    for (uint i = 0u; i < 64u; i += 4u) {
      *reinterpret_cast<threadgroup bfloat4 *>(dst + i) =
          key ? *reinterpret_cast<device const bfloat4 *>(key + offset + i) : bfloat4(bfloat(0.0f));
    }
  }
  static void load16_bf16(Ref key, threadgroup bfloat *dst, uint offset) {
#pragma unroll
    for (uint i = 0u; i < 16u; i += 4u) {
      *reinterpret_cast<threadgroup bfloat4 *>(dst + i) =
          key ? *reinterpret_cast<device const bfloat4 *>(key + offset + i) : bfloat4(bfloat(0.0f));
    }
  }
  template <uint Elems>
  static void load_nax_half(Ref key, threadgroup half *dst, uint offset) {
#pragma unroll
    for (uint i = 0u; i < Elems; i += 4u) {
      const bfloat4 bv = key ? *reinterpret_cast<device const bfloat4 *>(key + offset + i) : bfloat4(bfloat(0.0f));
      *reinterpret_cast<threadgroup half4 *>(dst + i) = half4(float4(bv));
    }
  }
};

struct PooledKeys {
  using Source = device const bfloat *;
  using Ref = device const bfloat *;
  static Ref none() { return nullptr; }
  static Ref resolve(device const bfloat *window, device const bfloat *ring, Source pool,
                     constant LatentAttentionParams &p, uint index) {
    if (!(index & LATENT_ATTENTION_WINDOW_KEY)) return pool + ulong(index) * kDim;
    const uint slot = index & ~LATENT_ATTENTION_WINDOW_KEY;
    return slot < p.ring ? ring + ulong(slot) * kDim : window + ulong(slot - p.ring) * kDim;
  }
  static bfloat4 load4_bf16(Ref key, uint d) { return Bf16KeyOps::load4_bf16(key, d); }
  static void load64_bf16(Ref key, threadgroup bfloat *dst, uint offset) { Bf16KeyOps::load64_bf16(key, dst, offset); }
  static void load16_bf16(Ref key, threadgroup bfloat *dst, uint offset) { Bf16KeyOps::load16_bf16(key, dst, offset); }
  template <uint Elems>
  static void load_nax_half(Ref key, threadgroup half *dst, uint offset) {
    Bf16KeyOps::load_nax_half<Elems>(key, dst, offset);
  }
};
struct PagedKeys {
  using Source = device const SplashKvPage *;
  using Ref = device const bfloat *;
  static Ref none() { return nullptr; }
  static Ref resolve(device const bfloat *window, device const bfloat *ring, Source pages,
                     constant LatentAttentionParams &p, uint index) {
    if (!(index & LATENT_ATTENTION_WINDOW_KEY)) {
      const SplashKvPage entry = pages[index / SplashKvPageTokens];
      const uint page = splash_kv_page_index(entry);
      return reinterpret_cast<device const bfloat *>(splash_kv_extent(entry, page) + p.kv.offset) +
             splash_kv_key_index<1, kDim>(page, 0, index % SplashKvPageTokens, 0);
    }
    const uint slot = index & ~LATENT_ATTENTION_WINDOW_KEY;
    return slot < p.ring ? ring + ulong(slot) * kDim : window + ulong(slot - p.ring) * kDim;
  }
  static bfloat4 load4_bf16(Ref key, uint d) { return Bf16KeyOps::load4_bf16(key, d); }
  static void load64_bf16(Ref key, threadgroup bfloat *dst, uint offset) { Bf16KeyOps::load64_bf16(key, dst, offset); }
  static void load16_bf16(Ref key, threadgroup bfloat *dst, uint offset) { Bf16KeyOps::load16_bf16(key, dst, offset); }
  template <uint Elems>
  static void load_nax_half(Ref key, threadgroup half *dst, uint offset) {
    Bf16KeyOps::load_nax_half<Elems>(key, dst, offset);
  }
};

// 无损打包 FP4 KV 页键句柄：窗口键仍读取 BF16 环/步缓冲，压缩键读取 K-slab 256B 半字节与 V-slab[0..63] 缩放（320B vs 1024B，3.20x 带宽缩减）。
struct PagedFp4KeyRef {
  device const bfloat *bf16;
  device const uchar *fp4_k;
  device const bfloat *fp4_s;
};
struct PagedFp4Keys {
  using Source = device const SplashKvPage *;
  using Ref = PagedFp4KeyRef;
  static Ref none() { return {nullptr, nullptr, nullptr}; }
  static Ref resolve(device const bfloat *window, device const bfloat *ring, Source pages,
                     constant LatentAttentionParams &p, uint index) {
    if (index & LATENT_ATTENTION_WINDOW_KEY) {
      const uint slot = index & ~LATENT_ATTENTION_WINDOW_KEY;
      return {slot < p.ring ? ring + ulong(slot) * kDim : window + ulong(slot - p.ring) * kDim, nullptr, nullptr};
    }
    const SplashKvPage entry = pages[index / SplashKvPageTokens];
    const uint page = splash_kv_page_index(entry);
    const uint token = index % SplashKvPageTokens;
    device const uchar *region = splash_kv_extent(entry, page) + p.kv.offset;
    const ulong tok_off = ulong(page) * kLatentFp4PageDataBytes + ulong(token) * kLatentFp4TokenBytes;
    const ulong values_off = ulong(p.kv.extent_pages) * kLatentFp4PageDataBytes;
    return {nullptr, region + tok_off,
            reinterpret_cast<device const bfloat *>(region + values_off + tok_off + kLatentFp4LatentScalesOffset)};
  }
  static bfloat4 load4_bf16(Ref r, uint d) {
    if (r.bf16) return *reinterpret_cast<device const bfloat4 *>(r.bf16 + d);
    if (!r.fp4_k) return bfloat4(bfloat(0.0f));
    const float s = float(r.fp4_s[d >> 4]);
    const uint byte_at = d >> 1;
    return latent_fp4_unpack4_bf16(r.fp4_k[byte_at], r.fp4_k[byte_at + 1u], s);
  }
  static void load64_bf16(Ref r, threadgroup bfloat *dst, uint offset) {
    if (r.bf16) {
      Bf16KeyOps::load64_bf16(r.bf16, dst, offset);
      return;
    }
    if (!r.fp4_k) {
      Bf16KeyOps::load64_bf16(nullptr, dst, offset);
      return;
    }
    const bfloat4 sc = *reinterpret_cast<device const bfloat4 *>(r.fp4_s + (offset >> 4));
    device const uint *nib = reinterpret_cast<device const uint *>(r.fp4_k + (offset >> 1));
    const uint4 w0 = *reinterpret_cast<device const uint4 *>(nib);
    const uint4 w1 = *reinterpret_cast<device const uint4 *>(nib + 4u);
    const float s0 = float(sc.x), s1 = float(sc.y), s2 = float(sc.z), s3 = float(sc.w);
    latent_fp4_unpack8_to_tg_bf16(w0.x, s0, dst + 0u);
    latent_fp4_unpack8_to_tg_bf16(w0.y, s0, dst + 8u);
    latent_fp4_unpack8_to_tg_bf16(w0.z, s1, dst + 16u);
    latent_fp4_unpack8_to_tg_bf16(w0.w, s1, dst + 24u);
    latent_fp4_unpack8_to_tg_bf16(w1.x, s2, dst + 32u);
    latent_fp4_unpack8_to_tg_bf16(w1.y, s2, dst + 40u);
    latent_fp4_unpack8_to_tg_bf16(w1.z, s3, dst + 48u);
    latent_fp4_unpack8_to_tg_bf16(w1.w, s3, dst + 56u);
  }
  static void load16_bf16(Ref r, threadgroup bfloat *dst, uint offset) {
    if (r.bf16) {
      Bf16KeyOps::load16_bf16(r.bf16, dst, offset);
      return;
    }
    if (!r.fp4_k) {
      Bf16KeyOps::load16_bf16(nullptr, dst, offset);
      return;
    }
    const float s = float(r.fp4_s[offset >> 4]);
    const uint2 w = *reinterpret_cast<device const uint2 *>(r.fp4_k + (offset >> 1));
    latent_fp4_unpack8_to_tg_bf16(w.x, s, dst + 0u);
    latent_fp4_unpack8_to_tg_bf16(w.y, s, dst + 8u);
  }
  template <uint Elems>
  static void load_nax_half(Ref r, threadgroup half *dst, uint offset) {
    static_assert(Elems == 16u || Elems == 32u, "FP4 NAX FP16 值加载步长必须为 16 或 32 维");
    if (r.bf16) {
      Bf16KeyOps::load_nax_half<Elems>(r.bf16, dst, offset);
      return;
    }
    if (!r.fp4_k) {
      Bf16KeyOps::load_nax_half<Elems>(nullptr, dst, offset);
      return;
    }
    if constexpr (Elems == 32u) {
      const bfloat2 sc = *reinterpret_cast<device const bfloat2 *>(r.fp4_s + (offset >> 4));
      const float s0 = float(sc.x), s1 = float(sc.y);
      const uint4 w = *reinterpret_cast<device const uint4 *>(r.fp4_k + (offset >> 1));
      latent_fp4_unpack8_to_tg_half(w.x, s0, dst + 0u);
      latent_fp4_unpack8_to_tg_half(w.y, s0, dst + 8u);
      latent_fp4_unpack8_to_tg_half(w.z, s1, dst + 16u);
      latent_fp4_unpack8_to_tg_half(w.w, s1, dst + 24u);
    } else {
      const float s = float(r.fp4_s[offset >> 4]);
      const uint2 w = *reinterpret_cast<device const uint2 *>(r.fp4_k + (offset >> 1));
      latent_fp4_unpack8_to_tg_half(w.x, s, dst + 0u);
      latent_fp4_unpack8_to_tg_half(w.y, s, dst + 8u);
    }
  }
};

// The scaled scores of every head of a row with LATENT_ATTENTION_KEY_BLOCK
// of its keys: each simdgroup takes some of the keys, each lane the heads
// lane and lane + 32.
template <class Keys>
inline void latent_scores(device const bfloat *q, device const bfloat *window, typename Keys::Source compressed,
                          device const uint *indices, device const uint *counts, device float *scores,
                          constant LatentAttentionParams &p, device const bfloat *ring, uint2 group, uint lane,
                          uint sg) {
  const uint row = group.x;
  if (row >= p.rows) return;
  const uint count = counts[row];
  device const bfloat *row_q = q + ulong(row) * p.heads * kDim;
  for (uint i = 0; i < kKeysPerSimdgroup; ++i) {
    const uint k = group.y * kKeyBlock + sg * kKeysPerSimdgroup + i;
    if (k >= count) return;
    const typename Keys::Ref key =
        Keys::resolve(window, ring, compressed, p, indices[ulong(row) * p.key_stride + k]);
    for (uint h = lane; h < p.heads; h += 32) {
      device const bfloat *head = row_q + ulong(h) * kDim;
      float sum = 0.0f;
      for (uint d = 0; d < kDim; d += 4)
        sum += dot(float4(*reinterpret_cast<device const bfloat4 *>(head + d)), float4(Keys::load4_bf16(key, d)));
      scores[(ulong(row) * p.heads + h) * p.key_stride + k] = sum * p.scale;
    }
  }
}
kernel void latent_attention_scores(device const bfloat *q [[buffer(0)]], device const bfloat *window [[buffer(1)]],
                                    device const bfloat *compressed [[buffer(2)]],
                                    device const uint *indices [[buffer(3)]], device const uint *counts [[buffer(4)]],
                                    device float *scores [[buffer(5)]],
                                    constant LatentAttentionParams &p [[buffer(7)]],
                                    device const bfloat *ring [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  latent_scores<PooledKeys>(q, window, compressed, indices, counts, scores, p, ring, group, lane, sg);
}
kernel void latent_attention_scores_paged(device const bfloat *q [[buffer(0)]],
                                          device const bfloat *window [[buffer(1)]],
                                          device const SplashKvPage *pages [[buffer(2)]],
                                          device const uint *indices [[buffer(3)]],
                                          device const uint *counts [[buffer(4)]],
                                          device float *scores [[buffer(5)]],
                                          constant LatentAttentionParams &p [[buffer(7)]],
                                          device const bfloat *ring [[buffer(6)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
  latent_scores<PagedKeys>(q, window, pages, indices, counts, scores, p, ring, group, lane, sg);
}
// 功能：无损 FP4 分页 KV 标量隐注意力分数入口。
// 参数：同 latent_attention_scores_paged。
// 返回值：无。
kernel void latent_attention_scores_paged_fp4(device const bfloat *q [[buffer(0)]],
                                              device const bfloat *window [[buffer(1)]],
                                              device const SplashKvPage *pages [[buffer(2)]],
                                              device const uint *indices [[buffer(3)]],
                                              device const uint *counts [[buffer(4)]],
                                              device float *scores [[buffer(5)]],
                                              constant LatentAttentionParams &p [[buffer(7)]],
                                              device const bfloat *ring [[buffer(6)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]]) {
  latent_scores<PagedFp4Keys>(q, window, pages, indices, counts, scores, p, ring, group, lane, sg);
}

// Each row's key list (LatentAttentionKeysParams): its window's slots in
// position order, then its selected groups, and their count; none past a
// limited lane's rows. A threadgroup per row; its threads count the
// selection's groups, which end at its first LATENT_INDEX_NONE.
kernel void latent_attention_keys(device const uint *positions [[buffer(0)]],
                                  device const uint *selected [[buffer(1)]],
                                  device uint *indices [[buffer(2)]],
                                  device uint *counts [[buffer(3)]],
                                  device const uint *limits [[buffer(4)]],
                                  constant LatentAttentionKeysParams &p [[buffer(5)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint partials[kThreads / 32];
  if (row >= p.rows) return;
  if (p.limited && row >= limits[p.lane]) {
    if (tid == 0) counts[row] = 0;
    return;
  }
  const uint position = positions[row];
  const uint avail = position >= p.floor ? (position - p.floor + 1u) : 0u;
  const uint window = min(p.window, avail);
  device uint *out = indices + ulong(row) * p.key_stride;
  for (uint i = tid; i < window; i += kThreads) {
    const uint key = position + 1 - window + i;
    const uint slot = !p.split ? key % p.ring : key < p.committed ? key % p.ring : p.ring + key - p.committed;
    out[i] = slot | LATENT_ATTENTION_WINDOW_KEY;
  }
  device const uint *groups = selected + ulong(row) * p.selected;
  uint count = 0;
  for (uint i = tid; i < p.selected; i += kThreads) count += groups[i] != kNoGroup;
  count = simd_sum(count);
  if (lane == 0) partials[sg] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total = 0;
  for (uint g = 0; g < kThreads / 32; ++g) total += partials[g];
  for (uint i = tid; i < total; i += kThreads) out[window + i] = p.ratio ? (groups[i] + 1) * p.ratio - 1 : groups[i];
  if (tid == 0) counts[row] = window + total;
}

// A head's scores of a row in place by their softmax beside its sink: exp(s -
// peak) over their sum plus exp(sink - peak), peak the largest of them and
// the sink. A simdgroup per row and head.
// 功能：执行单行单头的隐注意力 Softmax 归一化（支持 FP32 原地写回或单遍 FP16 值加权所需的 half 原地写回）。
//      保持 32 线程连续 128 字节合并访存与极低寄存器占用（最大化并发驻留度，2.5 KiB 头分数常驻 L1），
//      WriteF16=true 时将结果原地写入本头槽位前部（带宽减半；仅首轮 0..31 需 simdgroup_barrier，后续 2*k < 4*k 天然无重叠）。
// 参数：WriteF16 为 true 时写入 half 权重，false 时写回 float；scores/counts/sinks/p/group/lane 同核入口。
// 返回值：无（归一化权重写回 scores 对应头槽位）。
template <bool WriteF16>
inline void latent_softmax_impl(device float *scores, device const uint *counts, device const float *sinks,
                                constant LatentAttentionParams &p, uint2 group, uint lane) {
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
  if constexpr (WriteF16) {
    device half *sh = reinterpret_cast<device half *>(s);
    if (count > 0u) {
      const float w0 = lane < count ? exp(s[lane] - peak) * inverse : 0.0f;
      simdgroup_barrier(mem_flags::mem_device);
      if (lane < count) sh[lane] = half(w0);
    }
    for (uint k = 32u + lane; k < count; k += 32u) sh[k] = half(exp(s[k] - peak) * inverse);
  } else {
    for (uint k = lane; k < count; k += 32) s[k] = exp(s[k] - peak) * inverse;
  }
}

// 功能：隐注意力 Softmax 核入口（FP32 权重原地写回，供双 BF16/标量值加权使用）。
// 参数：scores/counts/sinks/p/group/lane 见 latent_softmax_impl。
// 返回值：无。
kernel void latent_attention_softmax(device float *scores [[buffer(0)]],
                                     device const uint *counts [[buffer(1)]],
                                     device const float *sinks [[buffer(2)]],
                                     constant LatentAttentionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  latent_softmax_impl<false>(scores, counts, sinks, p, group, lane);
}

// 功能：隐注意力 Softmax 核入口（FP16 权重原地写入各头槽位前部，供单遍 FP16 NAX 值加权零转换半带宽直读）。
// 参数：scores/counts/sinks/p/group/lane 见 latent_softmax_impl。
// 返回值：无。
kernel void latent_attention_softmax_f16(device float *scores [[buffer(0)]],
                                         device const uint *counts [[buffer(1)]],
                                         device const float *sinks [[buffer(2)]],
                                         constant LatentAttentionParams &p [[buffer(3)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
  latent_softmax_impl<true>(scores, counts, sinks, p, group, lane);
}

// 功能：256 线程低寄存器单趟读隐注意力 Softmax（count <= 3072 时每线程仅占 3 个 float4 寄存器、2 次线程组同步，
//      仅 1 次 float4 DRAM 读 + 1 次 fast::exp2 + 1 次 half4/float4 写回，消除原 32 线程核 3 遍读 DRAM 与 2 遍 exp 开销）。
// 参数：WriteF16 true 原地写入 half 权重，false 原地写回 float；scores/counts/sinks/p/group/tid/lane/sg/partials 核参数。
// 返回值：无。
template <bool WriteF16>
inline void latent_softmax_v4_impl(device float *scores, device const uint *counts, device const float *sinks,
                                   constant LatentAttentionParams &p, uint2 group, uint tid, uint lane, uint sg,
                                   threadgroup float *partials) {
  constexpr uint kSoftThreads = 256u;
  constexpr uint kSoftSgs = 8u;
  constexpr uint kVecStride = kSoftThreads * 4u;
  constexpr uint kMaxVecs = 3u;
  constexpr uint kFastCap = kMaxVecs * kVecStride;
  constexpr float kLog2E = 1.4426950408889634f;
  const uint row = group.x, h = group.y;
  if (row >= p.rows || h >= p.heads) return;
  const uint count = counts[row];
  device float *s = scores + (ulong(row) * p.heads + h) * p.key_stride;
  const float sink = sinks[h];
  const bool aligned4 = (p.key_stride & 3u) == 0u;

  if (count <= kFastCap) {
    float4 vals[kMaxVecs];
    float peak = sink;
#pragma unroll
    for (uint i = 0u; i < kMaxVecs; ++i) {
      const uint base = i * kVecStride + tid * 4u;
      float4 v = float4(-numeric_limits<float>::infinity());
      if (aligned4 && base + 4u <= count) {
        v = *reinterpret_cast<device const float4 *>(s + base);
        peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
      } else if (base < count) {
        if (base + 0u < count) { v.x = s[base + 0u]; peak = max(peak, v.x); }
        if (base + 1u < count) { v.y = s[base + 1u]; peak = max(peak, v.y); }
        if (base + 2u < count) { v.z = s[base + 2u]; peak = max(peak, v.z); }
        if (base + 3u < count) { v.w = s[base + 3u]; peak = max(peak, v.w); }
      }
      vals[i] = v;
    }
    peak = simd_max(peak);
    if (lane == 0u) partials[sg] = peak;
    // WriteF16 将原地把 half 权重写回 scores 前半段（与其它 simdgroup 刚读取的 float 区间别名重叠），
    // 必须带 mem_device 栅栏确保全线程组对 scores 的读取彻底完成后才允许写回，避免大张量下 L1/L2 写读竞态。
    threadgroup_barrier(WriteF16 ? (mem_flags::mem_threadgroup | mem_flags::mem_device) : mem_flags::mem_threadgroup);
    float gmax = partials[0];
#pragma unroll
    for (uint g = 1u; g < kSoftSgs; ++g) gmax = max(gmax, partials[g]);
    peak = gmax;

    float sum = 0.0f;
#pragma unroll
    for (uint i = 0u; i < kMaxVecs; ++i) {
      const uint base = i * kVecStride + tid * 4u;
      if (base + 4u <= count) {
        const float4 e = fast::exp2((vals[i] - peak) * kLog2E);
        vals[i] = e;
        sum += (e.x + e.y) + (e.z + e.w);
      } else if (base < count) {
        float4 e = float4(0.0f);
        if (base + 0u < count) { e.x = fast::exp2((vals[i].x - peak) * kLog2E); sum += e.x; }
        if (base + 1u < count) { e.y = fast::exp2((vals[i].y - peak) * kLog2E); sum += e.y; }
        if (base + 2u < count) { e.z = fast::exp2((vals[i].z - peak) * kLog2E); sum += e.z; }
        if (base + 3u < count) { e.w = fast::exp2((vals[i].w - peak) * kLog2E); sum += e.w; }
        vals[i] = e;
      }
    }
    sum = simd_sum(sum);
    // 使用独立的 partials[8..15] 槽位存放分片和，彻底消除与 partials[0..7] 峰值读取之间的写后读（WAR）竞态。
    if (lane == 0u) partials[kSoftSgs + sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = fast::exp2((sink - peak) * kLog2E);
#pragma unroll
    for (uint g = 0u; g < kSoftSgs; ++g) gsum += partials[kSoftSgs + g];
    const float inverse = 1.0f / gsum;

    if constexpr (WriteF16) {
      device half *sh = reinterpret_cast<device half *>(s);
#pragma unroll
      for (uint i = 0u; i < kMaxVecs; ++i) {
        const uint base = i * kVecStride + tid * 4u;
        if (aligned4 && base + 4u <= count) {
          *reinterpret_cast<device half4 *>(sh + base) = half4(vals[i] * inverse);
        } else if (base < count) {
          const float4 w = vals[i] * inverse;
          if (base + 0u < count) sh[base + 0u] = half(w.x);
          if (base + 1u < count) sh[base + 1u] = half(w.y);
          if (base + 2u < count) sh[base + 2u] = half(w.z);
          if (base + 3u < count) sh[base + 3u] = half(w.w);
        }
      }
    } else {
#pragma unroll
      for (uint i = 0u; i < kMaxVecs; ++i) {
        const uint base = i * kVecStride + tid * 4u;
        if (aligned4 && base + 4u <= count) {
          *reinterpret_cast<device float4 *>(s + base) = vals[i] * inverse;
        } else if (base < count) {
          const float4 w = vals[i] * inverse;
          if (base + 0u < count) s[base + 0u] = w.x;
          if (base + 1u < count) s[base + 1u] = w.y;
          if (base + 2u < count) s[base + 2u] = w.z;
          if (base + 3u < count) s[base + 3u] = w.w;
        }
      }
    }
    return;
  }

  // 超长 count（> 3072）通用 256 线程回退路径。
  float peak = sink;
  for (uint k = tid; k < count; k += kSoftThreads) peak = max(peak, s[k]);
  peak = simd_max(peak);
  if (lane == 0u) partials[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = partials[0];
#pragma unroll
  for (uint g = 1u; g < kSoftSgs; ++g) gmax = max(gmax, partials[g]);
  peak = gmax;

  float sum = 0.0f;
  for (uint k = tid; k < count; k += kSoftThreads) sum += fast::exp2((s[k] - peak) * kLog2E);
  sum = simd_sum(sum);
  if (lane == 0u) partials[kSoftSgs + sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gsum = fast::exp2((sink - peak) * kLog2E);
#pragma unroll
  for (uint g = 0u; g < kSoftSgs; ++g) gsum += partials[kSoftSgs + g];
  const float inverse = 1.0f / gsum;

  if constexpr (WriteF16) {
    device half *sh = reinterpret_cast<device half *>(s);
    for (uint block = 0u; block < count; block += kSoftThreads) {
      const uint k = block + tid;
      const float w = k < count ? fast::exp2((s[k] - peak) * kLog2E) * inverse : 0.0f;
      threadgroup_barrier(mem_flags::mem_device);
      if (k < count) sh[k] = half(w);
    }
  } else {
    for (uint k = tid; k < count; k += kSoftThreads) s[k] = fast::exp2((s[k] - peak) * kLog2E) * inverse;
  }
}

// 功能：256 线程寄存器驻留隐注意力 Softmax 核入口（FP32 写回）。
// 参数：scores/counts/sinks/p/group/tid/lane/sg 见 latent_softmax_v4_impl。
// 返回值：无。
kernel void latent_attention_softmax_v4(device float *scores [[buffer(0)]],
                                        device const uint *counts [[buffer(1)]],
                                        device const float *sinks [[buffer(2)]],
                                        constant LatentAttentionParams &p [[buffer(3)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[16];
  latent_softmax_v4_impl<false>(scores, counts, sinks, p, group, tid, lane, sg, partials);
}

// 功能：256 线程寄存器驻留隐注意力 Softmax 核入口（FP16 原地写回）。
// 参数：scores/counts/sinks/p/group/tid/lane/sg 见 latent_softmax_v4_impl。
// 返回值：无。
kernel void latent_attention_softmax_f16_v4(device float *scores [[buffer(0)]],
                                            device const uint *counts [[buffer(1)]],
                                            device const float *sinks [[buffer(2)]],
                                            constant LatentAttentionParams &p [[buffer(3)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[16];
  latent_softmax_v4_impl<true>(scores, counts, sinks, p, group, tid, lane, sg, partials);
}

// Each head's output of a row: its keys summed by its weights, fp32; with
// p.splits parts, part `split` of it, over that part of the keys, at
// out [rows][splits][heads][LATENT_ATTENTION_DIM]. A threadgroup per row,
// LATENT_ATTENTION_HEAD_BLOCK heads and part; a thread takes four values of
// each of the heads, so each key's value is read once for them.
template <class Keys>
inline void latent_values(device const float *weights, device const bfloat *window, typename Keys::Source compressed,
                          device const uint *indices, device const uint *counts, device float *out,
                          constant LatentAttentionParams &p, device const bfloat *ring, uint3 group, uint tid) {
  const uint row = group.x, first = group.y * kHeadBlock, split = group.z, d = tid * 4;
  if (row >= p.rows || first >= p.heads || split >= p.splits || d >= kDim) return;
  const uint heads = min(kHeadBlock, p.heads - first);
  const uint count = counts[row], begin = split * count / p.splits, end = (split + 1) * count / p.splits;
  device const uint *row_indices = indices + ulong(row) * p.key_stride;
  device const float *row_weights = weights + (ulong(row) * p.heads + first) * p.key_stride;
  float4 sums[kHeadBlock];
  for (uint h = 0; h < kHeadBlock; ++h) sums[h] = 0.0f;
  for (uint k = begin; k < end; ++k) {
    const float4 value = float4(Keys::load4_bf16(Keys::resolve(window, ring, compressed, p, row_indices[k]), d));
    for (uint h = 0; h < kHeadBlock; ++h)
      if (h < heads) sums[h] = fma(float4(row_weights[ulong(h) * p.key_stride + k]), value, sums[h]);
  }
  device float *row_out = out + ((ulong(row) * p.splits + split) * p.heads + first) * kDim + d;
  for (uint h = 0; h < heads; ++h) *reinterpret_cast<device float4 *>(row_out + ulong(h) * kDim) = sums[h];
}
kernel void latent_attention_values(device const float *weights [[buffer(0)]],
                                    device const bfloat *window [[buffer(1)]],
                                    device const bfloat *compressed [[buffer(2)]],
                                    device const uint *indices [[buffer(3)]], device const uint *counts [[buffer(4)]],
                                    device float *out [[buffer(5)]], constant LatentAttentionParams &p [[buffer(7)]],
                                    device const bfloat *ring [[buffer(6)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  latent_values<PooledKeys>(weights, window, compressed, indices, counts, out, p, ring, group, tid);
}
kernel void latent_attention_values_paged(device const float *weights [[buffer(0)]],
                                          device const bfloat *window [[buffer(1)]],
                                          device const SplashKvPage *pages [[buffer(2)]],
                                          device const uint *indices [[buffer(3)]],
                                          device const uint *counts [[buffer(4)]], device float *out [[buffer(5)]],
                                          constant LatentAttentionParams &p [[buffer(7)]],
                                          device const bfloat *ring [[buffer(6)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  latent_values<PagedKeys>(weights, window, pages, indices, counts, out, p, ring, group, tid);
}
// 功能：无损 FP4 分页 KV 标量隐注意力值加权入口。
// 参数：同 latent_attention_values_paged。
// 返回值：无。
kernel void latent_attention_values_paged_fp4(device const float *weights [[buffer(0)]],
                                              device const bfloat *window [[buffer(1)]],
                                              device const SplashKvPage *pages [[buffer(2)]],
                                              device const uint *indices [[buffer(3)]],
                                              device const uint *counts [[buffer(4)]],
                                              device float *out [[buffer(5)]],
                                              constant LatentAttentionParams &p [[buffer(7)]],
                                              device const bfloat *ring [[buffer(6)]],
                                              uint3 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
  latent_values<PagedFp4Keys>(weights, window, pages, indices, counts, out, p, ring, group, tid);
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
                              constant LatentAttentionParams &p, device const bfloat *ring, uint2 group, uint tid,
                              uint lane, uint sg, threadgroup bfloat *queries, threadgroup bfloat *keys) {
  const uint row = group.x, first = group.y * kMmaKeys;
  if (row >= p.rows) return;
  const uint count = counts[row];
  if (first >= count) return;
  device const bfloat *row_q = q + ulong(row) * p.heads * kDim;
  // The thread's share of the staging: head tid / 2's 32 values of a chunk,
  // and key tid / 2's.
  const uint stage = tid / 2, part = (tid % 2) * 32;
  device const bfloat *head = stage < p.heads ? row_q + ulong(stage) * kDim : nullptr;
  const typename Keys::Ref key =
      first + stage < count
          ? Keys::resolve(window, ring, compressed, p, indices[ulong(row) * p.key_stride + first + stage])
          : Keys::none();
  const sgmatrix::Lane m = sgmatrix::lane_map(lane);
  float2 acc[2][kMmaKeys / 8];
  for (uint a = 0; a < 2; ++a)
    for (uint b = 0; b < kMmaKeys / 8; ++b) acc[a][b] = 0.0f;
  for (uint chunk = 0; chunk < kDim; chunk += kMmaChunk) {
    for (uint i = 0; i < 32; i += 4) {
      *reinterpret_cast<threadgroup bfloat4 *>(queries + stage * kMmaChunk + part + i) =
          head ? *reinterpret_cast<device const bfloat4 *>(head + chunk + part + i) : bfloat4(bfloat(0.0f));
      const bfloat4 v = Keys::load4_bf16(key, chunk + part + i);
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
kernel void latent_attention_scores_mma(device const bfloat *q [[buffer(0)]],
                                        device const bfloat *window [[buffer(1)]],
                                        device const bfloat *compressed [[buffer(2)]],
                                        device const uint *indices [[buffer(3)]],
                                        device const uint *counts [[buffer(4)]], device float *scores [[buffer(5)]],
                                        constant LatentAttentionParams &p [[buffer(7)]],
                                        device const bfloat *ring [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat queries[kMmaHeads * kMmaChunk];
  threadgroup bfloat keys[kMmaChunk * kMmaKeys];
  latent_scores_mma<PooledKeys>(q, window, compressed, indices, counts, scores, p, ring, group, tid, lane, sg, queries,
                                keys);
}
kernel void latent_attention_scores_mma_paged(device const bfloat *q [[buffer(0)]],
                                              device const bfloat *window [[buffer(1)]],
                                              device const SplashKvPage *pages [[buffer(2)]],
                                              device const uint *indices [[buffer(3)]],
                                              device const uint *counts [[buffer(4)]],
                                              device float *scores [[buffer(5)]],
                                              constant LatentAttentionParams &p [[buffer(7)]],
                                              device const bfloat *ring [[buffer(6)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat queries[kMmaHeads * kMmaChunk];
  threadgroup bfloat keys[kMmaChunk * kMmaKeys];
  latent_scores_mma<PagedKeys>(q, window, pages, indices, counts, scores, p, ring, group, tid, lane, sg, queries,
                               keys);
}
// 功能：无损 FP4 分页 KV 8x8 sgmatrix 隐注意力分数入口。
// 参数：同 latent_attention_scores_mma_paged。
// 返回值：无。
kernel void latent_attention_scores_mma_paged_fp4(device const bfloat *q [[buffer(0)]],
                                                  device const bfloat *window [[buffer(1)]],
                                                  device const SplashKvPage *pages [[buffer(2)]],
                                                  device const uint *indices [[buffer(3)]],
                                                  device const uint *counts [[buffer(4)]],
                                                  device float *scores [[buffer(5)]],
                                                  constant LatentAttentionParams &p [[buffer(7)]],
                                                  device const bfloat *ring [[buffer(6)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat queries[kMmaHeads * kMmaChunk];
  threadgroup bfloat keys[kMmaChunk * kMmaKeys];
  latent_scores_mma<PagedFp4Keys>(q, window, pages, indices, counts, scores, p, ring, group, tid, lane, sg, queries,
                                  keys);
}

// Each head's output of a row over LATENT_ATTENTION_MMA_VALUES of its latent
// values, in fp32: its weights [heads][keys] (the softmax of its scores) by
// the keys' values, 32 keys at a time staged as fp32 [keys][values]; simdgroup
// sg the heads 16 sg to 16 sg + 15 against every value of the block. Weights
// past the row's count read as zeros, and their keys stage zeros.
template <class Keys>
inline void latent_values_mma(device const float *weights, device const bfloat *window,
                              typename Keys::Source compressed, device const uint *indices, device const uint *counts,
                              device float *out, constant LatentAttentionParams &p, device const bfloat *ring,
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
    const typename Keys::Ref key =
        k < count ? Keys::resolve(window, ring, compressed, p, row_indices[k]) : Keys::none();
    for (uint i = 0; i < 16; i += 4)
      *reinterpret_cast<threadgroup float4 *>(values + stage * kMmaValues + part + i) =
          float4(Keys::load4_bf16(key, first + part + i));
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
    device float *row_out = out + (ulong(row) * p.heads + h) * kDim + first;
    for (uint b = 0; b < kMmaValues / 8; ++b) *reinterpret_cast<device float2 *>(row_out + b * 8 + m.fn) = acc[i][b];
  }
}
kernel void latent_attention_values_mma(device const float *weights [[buffer(0)]],
                                        device const bfloat *window [[buffer(1)]],
                                        device const bfloat *compressed [[buffer(2)]],
                                        device const uint *indices [[buffer(3)]],
                                        device const uint *counts [[buffer(4)]], device float *out [[buffer(5)]],
                                        constant LatentAttentionParams &p [[buffer(7)]],
                                        device const bfloat *ring [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[kMmaValueKeys * kMmaValues];
  latent_values_mma<PooledKeys>(weights, window, compressed, indices, counts, out, p, ring, group, tid, lane, sg,
                                values);
}
kernel void latent_attention_values_mma_paged(device const float *weights [[buffer(0)]],
                                              device const bfloat *window [[buffer(1)]],
                                              device const SplashKvPage *pages [[buffer(2)]],
                                              device const uint *indices [[buffer(3)]],
                                              device const uint *counts [[buffer(4)]],
                                              device float *out [[buffer(5)]],
                                              constant LatentAttentionParams &p [[buffer(7)]],
                                              device const bfloat *ring [[buffer(6)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[kMmaValueKeys * kMmaValues];
  latent_values_mma<PagedKeys>(weights, window, pages, indices, counts, out, p, ring, group, tid, lane, sg, values);
}
// 功能：无损 FP4 分页 KV 8x8 sgmatrix 隐注意力值加权入口。
// 参数：同 latent_attention_values_mma_paged。
// 返回值：无。
kernel void latent_attention_values_mma_paged_fp4(device const float *weights [[buffer(0)]],
                                                  device const bfloat *window [[buffer(1)]],
                                                  device const SplashKvPage *pages [[buffer(2)]],
                                                  device const uint *indices [[buffer(3)]],
                                                  device const uint *counts [[buffer(4)]],
                                                  device float *out [[buffer(5)]],
                                                  constant LatentAttentionParams &p [[buffer(7)]],
                                                  device const bfloat *ring [[buffer(6)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[kMmaValueKeys * kMmaValues];
  latent_values_mma<PagedFp4Keys>(weights, window, pages, indices, counts, out, p, ring, group, tid, lane, sg, values);
}

// Metal 4 NAX 大瓦片隐注意力（64x64x64 Q@K^T 与 64x128x32 双 BF16 残差 P@V）：
// 相比 8x8 sgmatrix 路径，使用 M5 原生 NAX matmul2d 大瓦片（高算术强度、每线程仅 32 个 FP32 累加寄存器、零溢出），
// 同时将 values 阶段的输出分块从 64 维扩至 128 维使键查表与加载次数减半，并在双 BF16 拆分下保持误差 < 1e-4。
constant constexpr ushort kNaxHeads = LATENT_ATTENTION_NAX_HEADS;
constant constexpr ushort kNaxScoreKeys = LATENT_ATTENTION_NAX_SCORE_KEYS;
constant constexpr ushort kNaxScoreK = LATENT_ATTENTION_NAX_SCORE_K;
constant constexpr ushort kNaxScoreThreads = LATENT_ATTENTION_NAX_SCORE_THREADS;
constant constexpr ushort kNaxValDim = LATENT_ATTENTION_NAX_VALUE_DIM;
constant constexpr ushort kNaxValKeys = LATENT_ATTENTION_NAX_VALUE_KEYS;
constant constexpr ushort kNaxValThreads = LATENT_ATTENTION_NAX_VALUE_THREADS;
static_assert(kNaxHeads == 64 && kNaxScoreKeys == 64 && kNaxScoreK == 128 && kNaxScoreThreads == 128 &&
                  kNaxValDim == 128 && kNaxValKeys == 32 && kNaxValThreads == 256,
              "Metal 4 NAX 隐注意力分块常量必须与 64x64x128 / 64x128x32 瓦片匹配");

// 功能：使用 Metal 4 NAX matmul2d(64, 64, 128) 计算单行 64 个头对 64 个键的缩放点积分数（4 轮完成 512 维）。
// 参数：q 查询矩阵 [rows][64][512]；window/ring 局部窗口隐向量；compressed 压缩键池或页表；
//      indices/counts 键索引与键数；scores 输出分数 [rows][64][key_stride]；p 隐注意力参数；
//      group/tid 线程组与线程索引；keys_stage 16 KiB 键共享内存。
// 返回值：无（有效键范围内的缩放分数写入 scores）。
template <class Keys>
inline void latent_scores_nax(device bfloat *q, device const bfloat *window, typename Keys::Source compressed,
                              device const uint *indices, device const uint *counts, device float *scores,
                              constant LatentAttentionParams &p, device const bfloat *ring, uint2 group, uint tid,
                              threadgroup bfloat *keys_stage) {
  using namespace mpp::tensor_ops;
  const uint row = group.x, first = group.y * kNaxScoreKeys;
  if (row >= p.rows || p.heads != kNaxHeads) return;
  const uint count = counts[row];
  if (first >= count) return;

  device bfloat *row_q = q + ulong(row) * kNaxHeads * kDim;
  const uint key_idx = tid / 2, d_part = (tid % 2) * 64;
  const typename Keys::Ref key_ptr =
      first + key_idx < count
          ? Keys::resolve(window, ring, compressed, p, indices[ulong(row) * p.key_stride + first + key_idx])
          : Keys::none();

  auto qt = tensor(row_q, dextents<int, 2>{int(kDim), int(kNaxHeads)}, array<int, 2>{1, int(kDim)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> kvt(
      keys_stage, dextents<int, 2>{int(kNaxScoreK), int(kNaxScoreKeys)}, array<int, 2>{1, int(kNaxScoreK)});
  auto kv0 = kvt.template slice<kNaxScoreK, kNaxScoreKeys>(0, 0);

  constexpr auto desc_mul = matmul2d_descriptor(kNaxHeads, kNaxScoreKeys, kNaxScoreK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(kNaxHeads, kNaxScoreKeys, kNaxScoreK, false, true, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<kNaxScoreThreads / 32>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<kNaxScoreThreads / 32>> op_acc;
  auto q0 = qt.template slice<kNaxScoreK, kNaxHeads>(0, 0);
  auto acc = op_mul.template get_destination_cooperative_tensor<decltype(q0), decltype(kv0), float>();

  for (uint chunk = 0; chunk < kDim; chunk += kNaxScoreK) {
    Keys::load64_bf16(key_ptr, keys_stage + key_idx * kNaxScoreK + d_part, chunk + d_part);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto q_slice = qt.template slice<kNaxScoreK, kNaxHeads>(int(chunk), 0);
    if (chunk == 0) op_mul.run(q_slice, kv0, acc);
    else op_acc.run(q_slice, kv0, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] *= p.scale;

  device float *row_scores = scores + ulong(row) * kNaxHeads * p.key_stride + first;
  const int valid_keys = int(min(uint(kNaxScoreKeys), count - first));
  auto st = tensor(row_scores, dextents<int, 2>{valid_keys, int(kNaxHeads)}, array<int, 2>{1, int(p.key_stride)});
  acc.store(st);
}

// 功能：Metal 4 NAX 隐注意力分数核入口（池化压缩键）。
// 参数：q/window/compressed/indices/counts/scores/ring/p/group/tid 见 latent_scores_nax。
// 返回值：无。
kernel void latent_attention_scores_nax(device bfloat *q [[buffer(0)]], device const bfloat *window [[buffer(1)]],
                                        device const bfloat *compressed [[buffer(2)]],
                                        device const uint *indices [[buffer(3)]],
                                        device const uint *counts [[buffer(4)]], device float *scores [[buffer(5)]],
                                        device const bfloat *ring [[buffer(6)]],
                                        constant LatentAttentionParams &p [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat keys_stage[kNaxScoreKeys * kNaxScoreK];
  latent_scores_nax<PooledKeys>(q, window, compressed, indices, counts, scores, p, ring, group, tid, keys_stage);
}

// 功能：Metal 4 NAX 隐注意力分数核入口（分页 KV 压缩键）。
// 参数：q/window/pages/indices/counts/scores/ring/p/group/tid 见 latent_scores_nax。
// 返回值：无。
kernel void latent_attention_scores_nax_paged(device bfloat *q [[buffer(0)]],
                                              device const bfloat *window [[buffer(1)]],
                                              device const SplashKvPage *pages [[buffer(2)]],
                                              device const uint *indices [[buffer(3)]],
                                              device const uint *counts [[buffer(4)]],
                                              device float *scores [[buffer(5)]],
                                              device const bfloat *ring [[buffer(6)]],
                                              constant LatentAttentionParams &p [[buffer(7)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat keys_stage[kNaxScoreKeys * kNaxScoreK];
  latent_scores_nax<PagedKeys>(q, window, pages, indices, counts, scores, p, ring, group, tid, keys_stage);
}

// 功能：Metal 4 NAX 隐注意力分数核入口（无损 FP4 分页 KV 压缩键）。
// 参数：同 latent_attention_scores_nax_paged。
// 返回值：无。
kernel void latent_attention_scores_nax_paged_fp4(device bfloat *q [[buffer(0)]],
                                                  device const bfloat *window [[buffer(1)]],
                                                  device const SplashKvPage *pages [[buffer(2)]],
                                                  device const uint *indices [[buffer(3)]],
                                                  device const uint *counts [[buffer(4)]],
                                                  device float *scores [[buffer(5)]],
                                                  device const bfloat *ring [[buffer(6)]],
                                                  constant LatentAttentionParams &p [[buffer(7)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat keys_stage[kNaxScoreKeys * kNaxScoreK];
  latent_scores_nax<PagedFp4Keys>(q, window, pages, indices, counts, scores, p, ring, group, tid, keys_stage);
}

// 功能：多道合并 Metal 4 NAX 隐注意力分数核入口（池化压缩键，按 lane = row / lane_rows 索引各道窗口环与压缩池）。
// 参数：q/window/indices/counts/scores 合并后的全道张量；bp 多道参数；lane_addrs 地址表（前 lanes 项为 ring，后 lanes 项为 pool）。
// 返回值：无。
kernel void latent_attention_scores_nax_batched(device bfloat *q [[buffer(0)]],
                                                device const bfloat *window [[buffer(1)]],
                                                device const uint *indices [[buffer(2)]],
                                                device const uint *counts [[buffer(3)]],
                                                device float *scores [[buffer(4)]],
                                                constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                constant ulong *lane_addrs [[buffer(6)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const bfloat *lane_pool = reinterpret_cast<device const bfloat *>(lane_addrs[bp.lanes + lane]);
  alignas(16) threadgroup bfloat keys_stage[kNaxScoreKeys * kNaxScoreK];
  latent_scores_nax<PooledKeys>(q, lane_window, lane_pool, indices, counts, scores, bp.base, lane_ring, group, tid,
                                keys_stage);
}

// 功能：多道合并 Metal 4 NAX 隐注意力分数核入口（分页 KV 压缩键，按 lane = row / lane_rows 索引各道窗口环与页表）。
// 参数：q/window/indices/counts/scores 合并后的全道张量；bp 多道参数；lane_addrs 地址表（前 lanes 项为 ring，后 lanes 项为 pageTable）。
// 返回值：无。
kernel void latent_attention_scores_nax_batched_paged(device bfloat *q [[buffer(0)]],
                                                      device const bfloat *window [[buffer(1)]],
                                                      device const uint *indices [[buffer(2)]],
                                                      device const uint *counts [[buffer(3)]],
                                                      device float *scores [[buffer(4)]],
                                                      constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                      constant ulong *lane_addrs [[buffer(6)]],
                                                      uint2 group [[threadgroup_position_in_grid]],
                                                      uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const SplashKvPage *lane_pages = reinterpret_cast<device const SplashKvPage *>(lane_addrs[bp.lanes + lane]);
  alignas(16) threadgroup bfloat keys_stage[kNaxScoreKeys * kNaxScoreK];
  latent_scores_nax<PagedKeys>(q, lane_window, lane_pages, indices, counts, scores, bp.base, lane_ring, group, tid,
                               keys_stage);
}

// 功能：多道合并 Metal 4 NAX 隐注意力分数核入口（无损 FP4 分页 KV 压缩键）。
// 参数：同 latent_attention_scores_nax_batched_paged。
// 返回值：无。
kernel void latent_attention_scores_nax_batched_paged_fp4(device bfloat *q [[buffer(0)]],
                                                          device const bfloat *window [[buffer(1)]],
                                                          device const uint *indices [[buffer(2)]],
                                                          device const uint *counts [[buffer(3)]],
                                                          device float *scores [[buffer(4)]],
                                                          constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                          constant ulong *lane_addrs [[buffer(6)]],
                                                          uint2 group [[threadgroup_position_in_grid]],
                                                          uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const SplashKvPage *lane_pages = reinterpret_cast<device const SplashKvPage *>(lane_addrs[bp.lanes + lane]);
  alignas(16) threadgroup bfloat keys_stage[kNaxScoreKeys * kNaxScoreK];
  latent_scores_nax<PagedFp4Keys>(q, lane_window, lane_pages, indices, counts, scores, bp.base, lane_ring, group, tid,
                                  keys_stage);
}

// Metal 4 NAX 值加权阶段线程组共享内存布局（16 KiB：vals 8 KiB + w_hi 4 KiB + w_lo 4 KiB）。
struct LatentValuesNaxScratch {
  alignas(16) bfloat vals[kNaxValKeys * kNaxValDim];
  alignas(16) bfloat w_hi[kNaxHeads * kNaxValKeys];
  alignas(16) bfloat w_lo[kNaxHeads * kNaxValKeys];
};

// 功能：使用 Metal 4 NAX matmul2d(64, 128, 32) 与双 BF16 权重残差拆分计算单行 64 头 128 维加权值输出（支持沿键维 Split-K）。
// 参数：weights Softmax 权重 [rows][64][key_stride]；window/ring 局部窗口隐向量；compressed 压缩键池或页表；
//      indices/counts 键索引与键数；out 输出缓冲（splits==1 为 [rows][64][512]，splits>1 为 [rows][splits][64][512]）；
//      p 隐注意力参数；group=(row, dim_tile, split)；tid 线程索引；scratch 16 KiB 线程组共享内存。
// 返回值：无（FP32 结果写入 out）。
template <class Keys>
inline void latent_values_nax(device const float *weights, device const bfloat *window,
                              typename Keys::Source compressed, device const uint *indices, device const uint *counts,
                              device float *out, constant LatentAttentionParams &p, device const bfloat *ring,
                              uint3 group, uint tid, threadgroup LatentValuesNaxScratch &scratch) {
  using namespace mpp::tensor_ops;
  const uint row = group.x, first_dim = group.y * kNaxValDim, split = group.z;
  const uint splits = max(p.splits, 1u);
  if (row >= p.rows || p.heads != kNaxHeads || first_dim >= kDim || split >= splits) return;
  const uint count = counts[row];
  const uint total_blocks = (count + kNaxValKeys - 1u) / kNaxValKeys;
  const uint b0 = splits > 1u ? (split * total_blocks) / splits : 0u;
  const uint b1 = splits > 1u ? ((split + 1u) * total_blocks) / splits : total_blocks;
  const uint block_begin = b0 * kNaxValKeys;
  const uint block_end = min(b1 * kNaxValKeys, count);

  device const uint *row_indices = indices + ulong(row) * p.key_stride;
  device const float *row_weights = weights + ulong(row) * kNaxHeads * p.key_stride;
  device float *row_out =
      out + (splits > 1u ? (ulong(row) * splits + split) : ulong(row)) * kNaxHeads * kDim + first_dim;

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> vt(
      scratch.vals, dextents<int, 2>{int(kNaxValDim), int(kNaxValKeys)}, array<int, 2>{1, int(kNaxValDim)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> wht(
      scratch.w_hi, dextents<int, 2>{int(kNaxValKeys), int(kNaxHeads)}, array<int, 2>{1, int(kNaxValKeys)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> wlt(
      scratch.w_lo, dextents<int, 2>{int(kNaxValKeys), int(kNaxHeads)}, array<int, 2>{1, int(kNaxValKeys)});
  auto v0 = vt.template slice<kNaxValDim, kNaxValKeys>(0, 0);
  auto wh0 = wht.template slice<kNaxValKeys, kNaxHeads>(0, 0);
  auto wl0 = wlt.template slice<kNaxValKeys, kNaxHeads>(0, 0);

  constexpr auto desc_pv = matmul2d_descriptor(kNaxHeads, kNaxValDim, kNaxValKeys, false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<kNaxValThreads / 32>> pv;
  auto acc = pv.template get_destination_cooperative_tensor<decltype(wh0), decltype(v0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;

  // 256 线程搬运 32x128 值矩阵（每线程 16 bf16 = 4 次 bfloat4）并加载拆分 64x32 权重（每线程 8 float）。
  const uint vk_idx = tid / 8, vd_off = (tid % 8) * 16;
  const uint wh_idx = tid / 4, wk_off = (tid % 4) * 8;
  device const float *head_weights = row_weights + ulong(wh_idx) * p.key_stride;

  for (uint block = block_begin; block < block_end; block += kNaxValKeys) {
    const uint gk = block + vk_idx;
    const typename Keys::Ref key_ptr =
        gk < count ? Keys::resolve(window, ring, compressed, p, row_indices[gk]) : Keys::none();
    Keys::load16_bf16(key_ptr, scratch.vals + vk_idx * kNaxValDim + vd_off, first_dim + vd_off);
#pragma unroll
    for (uint i = 0; i < 8; i += 4) {
      const uint k = block + wk_off + i;
      float4 wf;
      if (k + 4 <= count) {
        wf = *reinterpret_cast<device const float4 *>(head_weights + k);
      } else {
        wf = float4(k < count ? head_weights[k] : 0.0f, k + 1 < count ? head_weights[k + 1] : 0.0f,
                    k + 2 < count ? head_weights[k + 2] : 0.0f, k + 3 < count ? head_weights[k + 3] : 0.0f);
      }
      const bfloat4 hi = bfloat4(wf);
      const bfloat4 lo = bfloat4(wf - float4(hi));
      *reinterpret_cast<threadgroup bfloat4 *>(scratch.w_hi + wh_idx * kNaxValKeys + wk_off + i) = hi;
      *reinterpret_cast<threadgroup bfloat4 *>(scratch.w_lo + wh_idx * kNaxValKeys + wk_off + i) = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pv.run(wh0, v0, acc);
    pv.run(wl0, v0, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto ot = tensor(row_out, dextents<int, 2>{int(kNaxValDim), int(kNaxHeads)}, array<int, 2>{1, int(kDim)});
  acc.store(ot);
}

// 功能：Metal 4 NAX 隐注意力值加权核入口（池化压缩键）。
// 参数：weights/window/compressed/indices/counts/out/ring/p/group/tid 见 latent_values_nax。
// 返回值：无。
kernel void latent_attention_values_nax(device const float *weights [[buffer(0)]],
                                        device const bfloat *window [[buffer(1)]],
                                        device const bfloat *compressed [[buffer(2)]],
                                        device const uint *indices [[buffer(3)]],
                                        device const uint *counts [[buffer(4)]], device float *out [[buffer(5)]],
                                        device const bfloat *ring [[buffer(6)]],
                                        constant LatentAttentionParams &p [[buffer(7)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentValuesNaxScratch scratch;
  latent_values_nax<PooledKeys>(weights, window, compressed, indices, counts, out, p, ring, group, tid, scratch);
}

// 功能：Metal 4 NAX 隐注意力值加权核入口（分页 KV 压缩键）。
// 参数：weights/window/pages/indices/counts/out/ring/p/group/tid 见 latent_values_nax。
// 返回值：无。
kernel void latent_attention_values_nax_paged(device const float *weights [[buffer(0)]],
                                              device const bfloat *window [[buffer(1)]],
                                              device const SplashKvPage *pages [[buffer(2)]],
                                              device const uint *indices [[buffer(3)]],
                                              device const uint *counts [[buffer(4)]],
                                              device float *out [[buffer(5)]],
                                              device const bfloat *ring [[buffer(6)]],
                                              constant LatentAttentionParams &p [[buffer(7)]],
                                              uint3 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentValuesNaxScratch scratch;
  latent_values_nax<PagedKeys>(weights, window, pages, indices, counts, out, p, ring, group, tid, scratch);
}

// 功能：Metal 4 NAX 隐注意力双 BF16 残差值加权核入口（无损 FP4 分页 KV 压缩键）。
// 参数：同 latent_attention_values_nax_paged。
// 返回值：无。
kernel void latent_attention_values_nax_paged_fp4(device const float *weights [[buffer(0)]],
                                                  device const bfloat *window [[buffer(1)]],
                                                  device const SplashKvPage *pages [[buffer(2)]],
                                                  device const uint *indices [[buffer(3)]],
                                                  device const uint *counts [[buffer(4)]],
                                                  device float *out [[buffer(5)]],
                                                  device const bfloat *ring [[buffer(6)]],
                                                  constant LatentAttentionParams &p [[buffer(7)]],
                                                  uint3 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentValuesNaxScratch scratch;
  latent_values_nax<PagedFp4Keys>(weights, window, pages, indices, counts, out, p, ring, group, tid, scratch);
}

// 功能：多道合并 Metal 4 NAX 隐注意力双 BF16 残差值加权核入口（池化压缩键）。
// 参数：weights/window/indices/counts/out 全道合并张量；bp 多道参数；lane_addrs 地址表。
// 返回值：无。
kernel void latent_attention_values_nax_batched(device const float *weights [[buffer(0)]],
                                                device const bfloat *window [[buffer(1)]],
                                                device const uint *indices [[buffer(2)]],
                                                device const uint *counts [[buffer(3)]],
                                                device float *out [[buffer(4)]],
                                                constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                constant ulong *lane_addrs [[buffer(6)]],
                                                uint3 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const bfloat *lane_pool = reinterpret_cast<device const bfloat *>(lane_addrs[bp.lanes + lane]);
  threadgroup LatentValuesNaxScratch scratch;
  latent_values_nax<PooledKeys>(weights, lane_window, lane_pool, indices, counts, out, bp.base, lane_ring, group, tid,
                                scratch);
}

// 功能：多道合并 Metal 4 NAX 隐注意力双 BF16 残差值加权核入口（分页 KV 压缩键）。
// 参数：weights/window/indices/counts/out 全道合并张量；bp 多道参数；lane_addrs 地址表。
// 返回值：无。
kernel void latent_attention_values_nax_batched_paged(device const float *weights [[buffer(0)]],
                                                      device const bfloat *window [[buffer(1)]],
                                                      device const uint *indices [[buffer(2)]],
                                                      device const uint *counts [[buffer(3)]],
                                                      device float *out [[buffer(4)]],
                                                      constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                      constant ulong *lane_addrs [[buffer(6)]],
                                                      uint3 group [[threadgroup_position_in_grid]],
                                                      uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const SplashKvPage *lane_pages = reinterpret_cast<device const SplashKvPage *>(lane_addrs[bp.lanes + lane]);
  threadgroup LatentValuesNaxScratch scratch;
  latent_values_nax<PagedKeys>(weights, lane_window, lane_pages, indices, counts, out, bp.base, lane_ring, group, tid,
                               scratch);
}

// 功能：多道合并 Metal 4 NAX 隐注意力双 BF16 残差值加权核入口（无损 FP4 分页 KV 压缩键）。
// 参数：同 latent_attention_values_nax_batched_paged。
// 返回值：无。
kernel void latent_attention_values_nax_batched_paged_fp4(device const float *weights [[buffer(0)]],
                                                          device const bfloat *window [[buffer(1)]],
                                                          device const uint *indices [[buffer(2)]],
                                                          device const uint *counts [[buffer(3)]],
                                                          device float *out [[buffer(4)]],
                                                          constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                          constant ulong *lane_addrs [[buffer(6)]],
                                                          uint3 group [[threadgroup_position_in_grid]],
                                                          uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const SplashKvPage *lane_pages = reinterpret_cast<device const SplashKvPage *>(lane_addrs[bp.lanes + lane]);
  threadgroup LatentValuesNaxScratch scratch;
  latent_values_nax<PagedFp4Keys>(weights, lane_window, lane_pages, indices, counts, out, bp.base, lane_ring, group,
                                  tid, scratch);
}

// Metal 4 NAX 单遍 FP16 值加权共享内存布局（ValKeys=32 时 12 KiB，ValKeys=64 时 24 KiB）。
template <ushort ValKeys>
struct LatentValuesNaxF16Scratch {
  alignas(16) half vals[ValKeys * kNaxValDim];
  alignas(16) half w[kNaxHeads * ValKeys];
};

// 功能：使用 Metal 4 NAX 单遍 FP16 matmul2d(64, 128, ValKeys) 计算加权值输出并 FP32 累加，支持低行解码沿键维 Split-K 饱和多核。
//      隐向量源自 FP8 E4M3（幅值 <= 448）转 half 无损，Softmax 权重 [0, 1] 保留 10 位尾数（较后续 FP8 量化多 7 位保护），
//      当 p.splits > 1 时按 ValKeys 对齐切分键块写入 parts[row][split][64][512]，供 latent_attention_sum 归约合并。
// 参数：Keys 键存储策略；ValKeys 单轮处理的键块宽度（32 或 64）；weights/window/compressed/indices/counts/out/p/ring/group/tid/scratch 同 latent_values_nax。
// 返回值：无（FP32 结果写入 out）。
template <class Keys, ushort ValKeys>
inline void latent_values_nax_f16(device const float *weights, device const bfloat *window,
                                  typename Keys::Source compressed, device const uint *indices,
                                  device const uint *counts, device float *out, constant LatentAttentionParams &p,
                                  device const bfloat *ring, uint3 group, uint tid,
                                  threadgroup LatentValuesNaxF16Scratch<ValKeys> &scratch) {
  using namespace mpp::tensor_ops;
  static_assert(kNaxValThreads % ValKeys == 0 && ValKeys % 4u == 0, "FP16 值加权键块必须整除线程数且为 4 的倍数");
  const uint row = group.x, first_dim = group.y * kNaxValDim, split = group.z;
  const uint splits = max(p.splits, 1u);
  if (row >= p.rows || p.heads != kNaxHeads || first_dim >= kDim || split >= splits) return;
  const uint count = counts[row];
  const uint total_blocks = (count + ValKeys - 1u) / ValKeys;
  const uint b0 = splits > 1u ? (split * total_blocks) / splits : 0u;
  const uint b1 = splits > 1u ? ((split + 1u) * total_blocks) / splits : total_blocks;
  const uint block_begin = b0 * ValKeys;
  const uint block_end = min(b1 * ValKeys, count);

  device const uint *row_indices = indices + ulong(row) * p.key_stride;
  device const float *row_weights = weights + ulong(row) * kNaxHeads * p.key_stride;
  device float *row_out =
      out + (splits > 1u ? (ulong(row) * splits + split) : ulong(row)) * kNaxHeads * kDim + first_dim;

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> vt(
      scratch.vals, dextents<int, 2>{int(kNaxValDim), int(ValKeys)}, array<int, 2>{1, int(kNaxValDim)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> wt(
      scratch.w, dextents<int, 2>{int(ValKeys), int(kNaxHeads)}, array<int, 2>{1, int(ValKeys)});
  auto v0 = vt.template slice<kNaxValDim, ValKeys>(0, 0);
  auto w0 = wt.template slice<ValKeys, kNaxHeads>(0, 0);

  constexpr auto desc_pv = matmul2d_descriptor(kNaxHeads, kNaxValDim, ValKeys, false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<kNaxValThreads / 32>> pv;
  auto acc = pv.template get_destination_cooperative_tensor<decltype(w0), decltype(v0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;

  constexpr uint kThreadsPerKey = kNaxValThreads / ValKeys;
  constexpr uint kValElemsPerThread = kNaxValDim / kThreadsPerKey;
  constexpr uint kWeightElemsPerThread = ValKeys / 4u;
  const uint vk_idx = tid / kThreadsPerKey, vd_off = (tid % kThreadsPerKey) * kValElemsPerThread;
  const uint wh_idx = tid / 4u, wk_off = (tid % 4u) * kWeightElemsPerThread;
  // Softmax_f16 将各头的 FP16 权重原地写入该头原有 FP32 槽位前部（步幅仍为 key_stride * 4 字节），
  // 值加权阶段直接按 half4 读取，将权重 DRAM 流量减半且无需运行时 float->half 转换。
  device const half *head_weights = reinterpret_cast<device const half *>(row_weights + ulong(wh_idx) * p.key_stride);

  for (uint block = block_begin; block < block_end; block += ValKeys) {
    const uint gk = block + vk_idx;
    const typename Keys::Ref key_ptr =
        gk < count ? Keys::resolve(window, ring, compressed, p, row_indices[gk]) : Keys::none();
    Keys::template load_nax_half<kValElemsPerThread>(key_ptr, scratch.vals + vk_idx * kNaxValDim + vd_off,
                                                     first_dim + vd_off);
#pragma unroll
    for (uint i = 0; i < kWeightElemsPerThread; i += 4) {
      const uint k = block + wk_off + i;
      half4 wh;
      if (k + 4 <= count) {
        wh = *reinterpret_cast<device const half4 *>(head_weights + k);
      } else {
        wh = half4(k < count ? head_weights[k] : half(0.0f), k + 1 < count ? head_weights[k + 1] : half(0.0f),
                   k + 2 < count ? head_weights[k + 2] : half(0.0f), k + 3 < count ? head_weights[k + 3] : half(0.0f));
      }
      *reinterpret_cast<threadgroup half4 *>(scratch.w + wh_idx * ValKeys + wk_off + i) = wh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pv.run(w0, v0, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto ot = tensor(row_out, dextents<int, 2>{int(kNaxValDim), int(kNaxHeads)}, array<int, 2>{1, int(kDim)});
  acc.store(ot);
}

constant constexpr ushort kNaxValF16Keys = LATENT_ATTENTION_NAX_VALUE_F16_KEYS;

// 功能：Metal 4 NAX 单遍 FP16 值加权核入口（池化压缩键，默认键块宽度 kNaxValF16Keys）。
// 参数：weights/window/compressed/indices/counts/out/ring/p/group/tid 见 latent_values_nax_f16。
// 返回值：无。
kernel void latent_attention_values_nax_f16(device const float *weights [[buffer(0)]],
                                            device const bfloat *window [[buffer(1)]],
                                            device const bfloat *compressed [[buffer(2)]],
                                            device const uint *indices [[buffer(3)]],
                                            device const uint *counts [[buffer(4)]], device float *out [[buffer(5)]],
                                            device const bfloat *ring [[buffer(6)]],
                                            constant LatentAttentionParams &p [[buffer(7)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentValuesNaxF16Scratch<kNaxValF16Keys> scratch;
  latent_values_nax_f16<PooledKeys, kNaxValF16Keys>(weights, window, compressed, indices, counts, out, p, ring, group,
                                                    tid, scratch);
}

// 功能：Metal 4 NAX 单遍 FP16 值加权核入口（分页 KV 压缩键）。
// 参数：weights/window/pages/indices/counts/out/ring/p/group/tid 见 latent_values_nax_f16。
// 返回值：无。
kernel void latent_attention_values_nax_f16_paged(device const float *weights [[buffer(0)]],
                                                  device const bfloat *window [[buffer(1)]],
                                                  device const SplashKvPage *pages [[buffer(2)]],
                                                  device const uint *indices [[buffer(3)]],
                                                  device const uint *counts [[buffer(4)]],
                                                  device float *out [[buffer(5)]],
                                                  device const bfloat *ring [[buffer(6)]],
                                                  constant LatentAttentionParams &p [[buffer(7)]],
                                                  uint3 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentValuesNaxF16Scratch<kNaxValF16Keys> scratch;
  latent_values_nax_f16<PagedKeys, kNaxValF16Keys>(weights, window, pages, indices, counts, out, p, ring, group, tid,
                                                   scratch);
}

// 功能：Metal 4 NAX 单遍 FP16 值加权核入口（无损 FP4 分页 KV 压缩键）。
// 参数：同 latent_attention_values_nax_f16_paged。
// 返回值：无。
kernel void latent_attention_values_nax_f16_paged_fp4(device const float *weights [[buffer(0)]],
                                                      device const bfloat *window [[buffer(1)]],
                                                      device const SplashKvPage *pages [[buffer(2)]],
                                                      device const uint *indices [[buffer(3)]],
                                                      device const uint *counts [[buffer(4)]],
                                                      device float *out [[buffer(5)]],
                                                      device const bfloat *ring [[buffer(6)]],
                                                      constant LatentAttentionParams &p [[buffer(7)]],
                                                      uint3 group [[threadgroup_position_in_grid]],
                                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentValuesNaxF16Scratch<kNaxValF16Keys> scratch;
  latent_values_nax_f16<PagedFp4Keys, kNaxValF16Keys>(weights, window, pages, indices, counts, out, p, ring, group, tid,
                                                      scratch);
}

// 功能：多道合并 Metal 4 NAX 单遍 FP16 值加权核入口（池化压缩键）。
// 参数：weights/window/indices/counts/out 全道合并张量；bp 多道参数；lane_addrs 地址表。
// 返回值：无。
kernel void latent_attention_values_nax_f16_batched(device const float *weights [[buffer(0)]],
                                                    device const bfloat *window [[buffer(1)]],
                                                    device const uint *indices [[buffer(2)]],
                                                    device const uint *counts [[buffer(3)]],
                                                    device float *out [[buffer(4)]],
                                                    constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                    constant ulong *lane_addrs [[buffer(6)]],
                                                    uint3 group [[threadgroup_position_in_grid]],
                                                    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const bfloat *lane_pool = reinterpret_cast<device const bfloat *>(lane_addrs[bp.lanes + lane]);
  threadgroup LatentValuesNaxF16Scratch<kNaxValF16Keys> scratch;
  latent_values_nax_f16<PooledKeys, kNaxValF16Keys>(weights, lane_window, lane_pool, indices, counts, out, bp.base,
                                                    lane_ring, group, tid, scratch);
}

// 功能：多道合并 Metal 4 NAX 单遍 FP16 值加权核入口（分页 KV 压缩键）。
// 参数：weights/window/indices/counts/out 全道合并张量；bp 多道参数；lane_addrs 地址表。
// 返回值：无。
kernel void latent_attention_values_nax_f16_batched_paged(device const float *weights [[buffer(0)]],
                                                          device const bfloat *window [[buffer(1)]],
                                                          device const uint *indices [[buffer(2)]],
                                                          device const uint *counts [[buffer(3)]],
                                                          device float *out [[buffer(4)]],
                                                          constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                          constant ulong *lane_addrs [[buffer(6)]],
                                                          uint3 group [[threadgroup_position_in_grid]],
                                                          uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const SplashKvPage *lane_pages = reinterpret_cast<device const SplashKvPage *>(lane_addrs[bp.lanes + lane]);
  threadgroup LatentValuesNaxF16Scratch<kNaxValF16Keys> scratch;
  latent_values_nax_f16<PagedKeys, kNaxValF16Keys>(weights, lane_window, lane_pages, indices, counts, out, bp.base,
                                                   lane_ring, group, tid, scratch);
}

// 功能：多道合并 Metal 4 NAX 单遍 FP16 值加权核入口（无损 FP4 分页 KV 压缩键）。
// 参数：同 latent_attention_values_nax_f16_batched_paged。
// 返回值：无。
kernel void latent_attention_values_nax_f16_batched_paged_fp4(device const float *weights [[buffer(0)]],
                                                              device const bfloat *window [[buffer(1)]],
                                                              device const uint *indices [[buffer(2)]],
                                                              device const uint *counts [[buffer(3)]],
                                                              device float *out [[buffer(4)]],
                                                              constant LatentAttentionBatchedParams &bp [[buffer(5)]],
                                                              constant ulong *lane_addrs [[buffer(6)]],
                                                              uint3 group [[threadgroup_position_in_grid]],
                                                              uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= bp.base.rows || bp.base.heads != kNaxHeads) return;
  const uint lane = row / bp.lane_rows;
  device const bfloat *lane_window = window + ulong(lane) * bp.lane_rows * kDim;
  device const bfloat *lane_ring = reinterpret_cast<device const bfloat *>(lane_addrs[lane]);
  device const SplashKvPage *lane_pages = reinterpret_cast<device const SplashKvPage *>(lane_addrs[bp.lanes + lane]);
  threadgroup LatentValuesNaxF16Scratch<kNaxValF16Keys> scratch;
  latent_values_nax_f16<PagedFp4Keys, kNaxValF16Keys>(weights, lane_window, lane_pages, indices, counts, out, bp.base,
                                                      lane_ring, group, tid, scratch);
}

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

// A sequence's ring after a step (LatentRingParams): a threadgroup per slot,
// a thread four values of its latent.
kernel void latent_ring_update(device const bfloat *ring_in [[buffer(0)]], device const bfloat *step [[buffer(1)]],
                               device bfloat *ring_out [[buffer(2)]], device const uint *retained [[buffer(3)]],
                               constant LatentRingParams &p [[buffer(4)]], uint slot [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tid * 4;
  if (slot >= p.ring || d >= kDim) return;
  const uint kept = p.retained ? min(uint(popcount(retained[p.lane])), p.rows) : p.rows, end = p.committed + kept;
  device const bfloat *from = ring_in + ulong(slot) * kDim;
  if (end) {
    const uint last = end - 1, back = (last + p.ring - slot) % p.ring;
    if (last >= back && last - back >= p.committed) from = step + ulong(last - back - p.committed) * kDim;
  }
  *reinterpret_cast<device bfloat4 *>(ring_out + ulong(slot) * kDim + d) =
      *reinterpret_cast<device const bfloat4 *>(from + d);
}

// A paired KV source's open group after a verify (LatentOpenParams): a thread
// per value of its kv and gate projections.
kernel void latent_open_commit(device const float *kv [[buffer(0)]], device const float *gate [[buffer(1)]],
                               device float *open [[buffer(2)]], device const uint *retained [[buffer(3)]],
                               constant LatentOpenParams &p [[buffer(4)]], uint d [[thread_position_in_grid]]) {
  const uint kept = popcount(retained[p.lane]);
  if (d >= p.width || !((p.committed + kept) & 1)) return;
  const ulong row = ulong(kept) * p.width;
  open[d] = kv[row + d];
  open[p.width + d] = gate[row + d];
}

// A decode step's rows between its packed layout and lanes of p.stride rows
// (LatentLaneRowsParams): a thread per word of a row of the lanes' rows.
kernel void latent_lane_rows(device const uint *from [[buffer(0)]], device uint *to [[buffer(1)]],
                             device const SplashLaneRows *packed [[buffer(2)]], device uint *counts [[buffer(3)]],
                             device SplashLaneRows *strided [[buffer(4)]], device uint *positions [[buffer(5)]],
                             device uint *groups [[buffer(6)]], constant LatentLaneRowsParams &p [[buffer(7)]],
                             uint2 at [[thread_position_in_grid]]) {
  const uint word = at.x, row = at.y, lane = row / p.stride, i = row % p.stride;
  if (word >= p.words || lane >= p.lanes) return;
  const SplashLaneRows layout = packed[lane];
  if (!p.gather) {
    if (i < layout.rows) to[ulong(layout.first + i) * p.words + word] = from[ulong(row) * p.words + word];
    return;
  }
  to[ulong(row) * p.words + word] = from[ulong(layout.first + (i < layout.rows ? i : 0)) * p.words + word];
  if (word) return;
  const uint committed = p.committed[lane];
  positions[row] = committed + i;
  for (uint kind = 0; kind < 2; ++kind) {
    const uint ratio = 2 - kind;
    device uint *lane_groups = groups + ulong(lane * 2 + kind) * p.group_stride;
    lane_groups[i] = (committed / ratio + i) * ratio;
    if (i + 1 == p.stride) lane_groups[p.stride] = (committed / ratio + p.stride) * ratio;
  }
  if (i) return;
  counts[lane] = layout.rows;
  strided[lane] = {lane * p.stride, layout.rows};
}
