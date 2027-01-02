#pragma once

#include "metal/abi/TokenAttention.h"
#include "metal/kernels/common/chunk_softmax.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/token_rows.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// The query heads of one row over the tokens [begin, end) it attends, gathered a step at a time. Weights are
// 2^(height - reference), a token's height being its score + log2 of its value's scale. A tile ends with
// finish(value, sum, head, dimension) for each weighted sum of values and its head's sum of weights.

constant constexpr ushort kTokenDimension = TOKEN_ATTENTION_HEAD_DIMENSION, kTokenHeads = TOKEN_ATTENTION_QUERY_HEADS;
constant constexpr ushort kTokenSimdgroups = TOKEN_ATTENTION_THREADS / 32;
constant constexpr float kTokenScoreScale = SplashLog2E / 16.0f;
static_assert(kTokenDimension == 16 * 16, "a score's scale is one over the root of the head's dimension");

// `list` holds the slots of a row that sees more tokens than it attends.
template <typename CacheElement> struct TokenAttentionSource {
  device bfloat *queries;
  device const SplashKvPage *table;
  SplashKvAddressing<1, kTokenDimension, CacheElement> addressing;
  SplashTokenRow row;
  device const uint *list;
  uint begin;
  uint end;

  // The page of token `index` and its place there; past the end, the last token's.
  SplashKvPageTensors<CacheElement> page(uint index, thread uint &place) const {
    index = min(index, end - 1);
    const uint slot = list ? list[index] : row.slot(index);
    place = slot % SplashKvPageTokens;
    return addressing.page(table[slot / SplashKvPageTokens]);
  }
};

// Reads K/V into the registers of a simdgroup's own products, where MatmulLaneQuads puts them: Apple10 and Apple11. The
// largest weight of each step of a head is 2^SplashChunkHead.
struct TokenAttentionRegisters {
  static constexpr constant ushort Step = 256, Scored = Step / kTokenSimdgroups, KeySlice = 64, ValueSlice = 64;
  template <typename CacheElement> struct Scratch {
    alignas(16) half weights[kTokenHeads * Step];
    // Found once a token, whose slot and page are loads that wait for one another.
    device const CacheElement *values[Step];
    float largest[kTokenSimdgroups][kTokenHeads], sums[kTokenSimdgroups][kTokenHeads];
  };

  template <typename CacheElement, class Finish>
  static void run(TokenAttentionSource<CacheElement> source, threadgroup Scratch<CacheElement> &x, uint, ushort lane,
                  ushort sg, Finish finish) {
#pragma clang fp reassociate(off)
    using Lanes = MatmulLaneQuads;
    using Run = vec<CacheElement, 4>;
    constexpr ushort H = kTokenHeads, D = kTokenDimension, R = H / 8, Runs = Scored / 16, Held = Scored / 8;
    constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
    // Below every height, and finite, as two references are subtracted.
    constexpr float None = -0x1p100f;
    constexpr auto qk_descriptor =
        matmul2d_descriptor(H, Scored, KeySlice, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_descriptor =
        matmul2d_descriptor(H, 32, ValueSlice, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_descriptor, execution_simdgroup> qk;
    matmul2d<pv_descriptor, execution_simdgroup> pv;
    const auto queries = [&](ushort dimension) {
      return tensor(source.queries + dimension, extents<int, KeySlice, H>(), array<int, 2>{1, D});
    };
    const auto weights = [&](ushort token) {
      return tensor(x.weights + token, extents<int, ValueSlice, H>(), array<int, 2>{1, Step});
    };
    using Keys = decltype(qk.template get_right_input_cooperative_tensor<bfloat, CacheElement, float>());
    using Values = decltype(pv.template get_right_input_cooperative_tensor<half, CacheElement, float>());
    // The lane's rows are heads y + 8 r.
    const ushort2 at = Lanes::at(lane);
    float2 reference = None, total = 0.0f;
    float4 running[R][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    static_assert(R == 2, "a reference and a sum a row");
    for (uint first = source.begin; first < source.end; first += Step) {
      const uint own = first + sg * Scored;
      uint place;
      // The lane's keys: of tokens y + 8 j, dimensions x to x + 3 of every sixteen.
      device const Run *key[Held];
#pragma unroll
      for (ushort j = 0; j < Held; ++j) {
        const SplashKvPageTensors<CacheElement> page = source.page(own + at.y + 8 * j, place);
        key[j] = reinterpret_cast<device const Run *>(page.keys + place * D + at.x);
        if (at.x == 0) x.values[sg * Scored + at.y + 8 * j] = page.values + place * D;
      }
      auto dots = qk.template get_destination_cooperative_tensor<decltype(queries(0)), Keys, float>();
#pragma unroll
      for (ushort e = 0; e < Lanes::elements(R, Runs); ++e) dots[e] = 0.0f;
#pragma clang loop unroll(disable)
      for (ushort dimension = 0; dimension < D; dimension += KeySlice) {
        auto keys = qk.template get_right_input_cooperative_tensor<bfloat, CacheElement, float>();
#pragma unroll
        for (ushort t = 0; t < KeySlice / 16; ++t)
#pragma unroll
          for (ushort j = 0; j < Held; ++j) {
            const Run run = key[j][dimension / 4 + 4 * t];
#pragma unroll
            for (ushort i = 0; i < 4; ++i) keys[4 * (t * Held + j) + i] = run[i];
          }
        auto rows = queries(dimension);
        qk.run(rows, keys, dots);
      }
      // Its scores: of tokens x + 16 j to x + 16 j + 3.
      float4 heights[R][Runs], value_scales[Runs];
      float2 largest = None;
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const uint token = own + at.x + 16 * j;
        const bool4 held = token + uint4(0, 1, 2, 3) < source.end;
        float4 key_scale = 1.0f, value_scale = 1.0f;
        if constexpr (Quantized)
#pragma unroll
          for (ushort i = 0; i < 4; ++i) {
            const SplashKvPageTensors<CacheElement> page = source.page(token + i, place);
            key_scale[i] = page.key_scales[place];
            value_scale[i] = max(page.value_scales[place], SplashChunkLeastValueScale);
          }
        const float4 lift = Quantized ? log2(value_scale) : 0.0f;
        value_scales[j] = value_scale;
#pragma unroll
        for (ushort r = 0; r < R; ++r) {
          const ushort e = Lanes::element(r, j, Runs);
          const float4 dot(dots[e], dots[e + 1], dots[e + 2], dots[e + 3]);
          const float4 height = select(float4(None), fma(dot, key_scale * kTokenScoreScale, lift), held);
          largest[r] = max(largest[r], max(max(height.x, height.y), max(height.z, height.w)));
          heights[r][j] = height;
        }
      }
      largest = matmul_row_max(largest);
      if (at.x == 0)
#pragma unroll
        for (ushort r = 0; r < R; ++r) x.largest[sg][at.y + 8 * r] = largest[r];
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort g = 0; g < kTokenSimdgroups; ++g)
        largest = max(largest, float2(x.largest[g][at.y], x.largest[g][at.y + 8]));
      const float2 unit = largest - SplashChunkHead;
      float2 added = 0.0f;
#pragma unroll
      for (ushort r = 0; r < R; ++r)
#pragma unroll
        for (ushort j = 0; j < Runs; ++j) {
          const float4 weight = select(fast::exp2(heights[r][j] - unit[r]), float4(0.0f), heights[r][j] == None);
          added[r] += dot(weight, 1.0f / value_scales[j]);
          *reinterpret_cast<threadgroup half4 *>(x.weights + (at.y + 8 * r) * Step + sg * Scored + 16 * j + at.x) =
              half4(weight);
        }
      added = matmul_row_sum(added);
      if (at.x == 0)
#pragma unroll
        for (ushort r = 0; r < R; ++r) x.sums[sg][at.y + 8 * r] = added[r];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sums = pv.template get_destination_cooperative_tensor<decltype(weights(0)), Values, float>();
#pragma unroll
      for (ushort e = 0; e < H; ++e) sums[e] = 0.0f;
#pragma clang loop unroll(disable)
      for (ushort token = 0; token < Step; token += ValueSlice) {
        auto values = pv.template get_right_input_cooperative_tensor<half, CacheElement, float>();
#pragma unroll
        for (ushort e = 0; e < ValueSlice; e += 4) {
          const auto index = values.get_multidimensional_index(e);
          const Run run =
              *reinterpret_cast<device const Run *>(x.values[token + ushort(index[1])] + sg * 32 + uint(index[0]));
#pragma unroll
          for (ushort i = 0; i < 4; ++i) values[e + i] = run[i];
        }
        auto step_weights = weights(token);
        pv.run(step_weights, values, sums);
      }
      added = 0.0f;
#pragma unroll
      for (ushort g = 0; g < kTokenSimdgroups; ++g) added += float2(x.sums[g][at.y], x.sums[g][at.y + 8]);
      const float2 raised = max(reference, unit), keep = fast::exp2(reference - raised),
                   join = fast::exp2(unit - raised);
      reference = raised;
      total = total * keep + added * join;
#pragma unroll
      for (ushort r = 0; r < R; ++r)
#pragma unroll
        for (ushort j = 0; j < 2; ++j) {
          const ushort e = Lanes::element(r, j, 2);
          running[r][j] = fma(running[r][j], keep[r], float4(sums[e], sums[e + 1], sums[e + 2], sums[e + 3]) * join[r]);
        }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (ushort r = 0; r < R; ++r)
#pragma unroll
      for (ushort i = 0; i < 8; ++i)
        finish(running[r][i / 4][i % 4], total[r], at.y + 8 * r, sg * 32 + at.x + i / 4 * 16 + i % 4);
  }
};

// Of TokenAttentionStaged, whose references rise only as they must: the largest weight of a head's first step is
// 2^SplashChunkHead.
struct TokenAttentionSums {
  float reference[kTokenHeads], sums[kTokenHeads], rescale[kTokenHeads];

  void start(uint tid) threadgroup {
    if (tid >= kTokenHeads) return;
    reference[tid] = -INFINITY;
    sums[tid] = 0.0f;
  }
  // The head's reference for a step whose largest height is `largest`.
  float raised(uint head, float largest) const threadgroup { return max(reference[head], largest - SplashChunkHead); }
  // One thread a head.
  void raise(uint head, float largest) threadgroup {
    const float before = reference[head], after = raised(head, largest);
    rescale[head] = before == -INFINITY ? 0.0f : fast::exp2(before - after);
    sums[head] *= rescale[head];
    reference[head] = after;
  }
};

// Stages K/V in threadgroup memory for the threadgroup's products, on any GPU. Faster for the few tokens of a part.
struct TokenAttentionStaged {
  static constexpr constant ushort Step = 32;
  template <typename CacheElement> struct Scratch {
    alignas(16) CacheElement stage[Step * kTokenDimension];
    alignas(16) float scores[kTokenHeads * Step];
    alignas(16) half weights[kTokenHeads * Step];
    float2 scales[Step];  // of the step's keys and values
    TokenAttentionSums softmax;
  };

  template <typename CacheElement, class Finish>
  static void run(TokenAttentionSource<CacheElement> source, threadgroup Scratch<CacheElement> &x, uint tid,
                  ushort lane, ushort sg, Finish finish) {
#pragma clang fp reassociate(off)
    constexpr ushort H = kTokenHeads, D = kTokenDimension, OwnHeads = H / kTokenSimdgroups;
    constexpr uint Chunks = D * sizeof(CacheElement) / 16;
    constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
    constexpr auto qk_descriptor =
        matmul2d_descriptor(H, Step, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_descriptor =
        matmul2d_descriptor(H, D, Step, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_descriptor, execution_simdgroups<kTokenSimdgroups>> qk;
    matmul2d<pv_descriptor, execution_simdgroups<kTokenSimdgroups>> pv;
    auto queries = tensor(source.queries, extents<int, D, H>(), array<int, 2>{1, D});
    auto staged = tensor(x.stage, extents<int, D, Step>(), array<int, 2>{1, D});
    auto scores = tensor(x.scores, extents<int, Step, H>(), array<int, 2>{1, Step});
    auto weights = tensor(x.weights, extents<int, Step, H>(), array<int, 2>{1, Step});
    auto running = pv.template get_destination_cooperative_tensor<decltype(weights), decltype(staged), float>();
#pragma unroll
    for (ushort e = 0; e < H; ++e) running[e] = 0.0f;
    x.softmax.start(tid);
    // A thread's words of the stage, and where the step's keys and values keep them.
    constexpr uint Words = Step * Chunks / TOKEN_ATTENTION_THREADS;
    device const uint4 *keys[Words], *values[Words];
    const auto stage = [&](thread device const uint4 *const *from) {
#pragma unroll
      for (uint i = 0; i < Words; ++i)
        reinterpret_cast<threadgroup uint4 *>(x.stage)[tid + i * TOKEN_ATTENTION_THREADS] = *from[i];
    };
    for (uint first = source.begin; first < source.end; first += Step) {
#pragma unroll
      for (uint i = 0; i < Words; ++i) {
        const uint word = tid + i * TOKEN_ATTENTION_THREADS, token = word / Chunks, at = word % Chunks;
        uint place;
        const SplashKvPageTensors<CacheElement> page = source.page(first + token, place);
        keys[i] = reinterpret_cast<device const uint4 *>(page.keys + place * D) + at;
        values[i] = reinterpret_cast<device const uint4 *>(page.values + place * D) + at;
        if constexpr (Quantized)
          if (at == 0) x.scales[token] = float2(page.key_scales[place], page.value_scales[place]);
      }
      stage(keys);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto dots = qk.template get_destination_cooperative_tensor<decltype(queries), decltype(staged), float>();
      qk.run(queries, staged, dots);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      dots.store(scores);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool held = first + lane < source.end;
      const float2 scales = Quantized ? x.scales[lane] : 1.0f;
      const float height = Quantized ? log2(max(scales.y, SplashChunkLeastValueScale)) : 0.0f;
#pragma unroll
      for (ushort i = 0; i < OwnHeads; ++i) {
        const ushort head = sg * OwnHeads + i;
        const float score = held ? x.scores[head * Step + lane] * (scales.x * kTokenScoreScale) : -INFINITY;
        const float most = simd_max(score + height);
        const float weight = held ? fast::exp2(score - x.softmax.raised(head, most)) : 0.0f, added = simd_sum(weight);
        x.weights[head * Step + lane] = half(weight * scales.y);
        if (lane == 0) {
          x.softmax.raise(head, most);
          x.softmax.sums[head] += added;
        }
      }
      stage(values);
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort e = 0; e < H; ++e) running[e] *= x.softmax.rescale[running.get_multidimensional_index(e)[1]];
      pv.run(weights, staged, running);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (ushort e = 0; e < H; ++e) {
      const auto index = running.get_multidimensional_index(e);
      finish(float(running[e]), x.softmax.sums[index[1]], uint(index[1]), uint(index[0]));
    }
  }
};
