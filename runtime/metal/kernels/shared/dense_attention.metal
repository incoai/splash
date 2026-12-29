// Attention of a sequence over its own keys (metal/abi/DenseAttention.h).

#include "metal/abi/DenseAttention.h"
#include "metal/kernels/common/chunk_softmax.h"
#include "metal/kernels/common/matmul_lanes.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Grid {ceil(rows / 32), heads} of splash_dense_attention_threads(D) threads.
template <ushort D>
kernel void dense_attention(
    device bfloat *queries [[buffer(0)]],
    device bfloat *keys [[buffer(1)]],
    device bfloat *values [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    constant DenseAttentionParams &params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    constexpr ushort M = SPLASH_DENSE_ATTENTION_ROWS,
                     N = SPLASH_DENSE_ATTENTION_KEYS;
    constexpr ushort DQ = splash_dense_attention_padded(D);
    constexpr ushort Simdgroups = splash_dense_attention_threads(D) / 32;
    // Four or eight lanes own one row, each four consecutive keys of every 16 or 32.
    constexpr ushort LanesPerRow = Simdgroups * 32 / M;
    constexpr ushort Runs = N / (LanesPerRow * 4);
    static_assert(LanesPerRow * M == Simdgroups * 32 &&
                      (LanesPerRow == 4 || LanesPerRow == 8),
                  "whole rows, which two or three xor shuffles reduce");
    alignas(16) threadgroup float score_storage[M * N];
    alignas(16) threadgroup bfloat probabilities[M * N];
    threadgroup float row_sum[M];
    threadgroup float previous_scale[M];
    const ushort row = thread_index / LanesPerRow;
    const ushort part = thread_index % LanesPerRow;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const uint head = group.y;
    const uint query_start = group.x * M;
    const uint last_row = min(query_start + M, params.rows) - 1;
    const uint end_tile = (params.rows + N - 1) / N;
    const int q_stride = int(params.query_row_stride);
    const int k_stride = int(params.key_row_stride);
    const int v_stride = int(params.value_row_stride);
    device bfloat *q = queries + ulong(head) * params.query_head_stride +
        ulong(query_start) * params.query_row_stride;
    device bfloat *k = keys + ulong(head) * params.key_head_stride;
    device bfloat *v = values + ulong(head) * params.value_head_stride;
    device bfloat *out = output + ulong(head) * params.output_head_stride +
        ulong(query_start) * params.output_row_stride;

    auto qt = tensor(q, dextents<int, 2>{DQ, M}, array<int, 2>{1, q_stride});
    constexpr auto qk_descriptor =
        matmul2d_descriptor(M, N, DQ, false, true, false);
    matmul2d<qk_descriptor, execution_simdgroups<Simdgroups>> qk;
    auto q0 = qt.template slice<DQ, M>(0, 0);

    auto pt = tensor(probabilities, dextents<int, 2>{N, M},
                     array<int, 2>{1, N});
    auto p0 = pt.template slice<N, M>(0, 0);
    auto st = tensor(score_storage, dextents<int, 2>{N, M},
                     array<int, 2>{1, N});
    auto s0 = st.template slice<N, M>(0, 0);
    auto first_v = tensor(v, dextents<int, 2>{D, N},
                          array<int, 2>{1, v_stride});
    auto first_v0 = first_v.template slice<D, N>(0, 0);
    constexpr auto pv_descriptor = matmul2d_descriptor(
        M, D, N, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_descriptor, execution_simdgroups<Simdgroups>> pv;
    auto running = pv.template get_destination_cooperative_tensor<
        decltype(p0), decltype(first_v0), float>();
    // A padding element's coordinates need not name a row of the statistics.
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i))
            running[i] = 0.0f;
    }
    threadgroup const float4 *row_scores =
        reinterpret_cast<threadgroup const float4 *>(score_storage + row * N);
    threadgroup bfloat4 *row_probabilities =
        reinterpret_cast<threadgroup bfloat4 *>(probabilities + row * N);
    for (uint tile = 0; tile < end_tile; ++tile) {
        device bfloat *tile_k = k + ulong(tile) * N * k_stride;
        auto kt = tensor(tile_k, dextents<int, 2>{DQ, N},
                         array<int, 2>{1, k_stride});
        auto k0 = kt.template slice<DQ, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<
            decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int limit = int(params.rows) - int(tile * N);
        float logits[Runs * 4];
        float tile_max = -INFINITY;
        for (ushort r = 0; r < Runs; ++r) {
            const ushort run = r * LanesPerRow + part;
            const float4 score = row_scores[run] * params.scale;
            for (ushort j = 0; j < 4; ++j) {
                const int key = int(run * 4 + j);
                logits[r * 4 + j] = key < limit ? score[j] : -INFINITY;
                tile_max = max(tile_max, logits[r * 4 + j]);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        if (LanesPerRow == 8)
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 4));
        // Key 0 of every tile lies below `limit`, so each row's maximum is finite from the first tile on.
        const float next_max = max(running_max, tile_max);
        const float scale = fast::exp(running_max - next_max);
        float tile_sum = 0.0f;
        for (ushort r = 0; r < Runs; ++r) {
            float4 exponents;
            for (ushort j = 0; j < 4; ++j) {
                exponents[j] = fast::exp(logits[r * 4 + j] - next_max);
                tile_sum += exponents[j];
            }
            row_probabilities[r * LanesPerRow + part] = bfloat4(exponents);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        if (LanesPerRow == 8)
            tile_sum += simd_shuffle_xor(tile_sum, 4);
        running_sum = running_sum * scale + tile_sum;
        running_max = next_max;
        if (part == 0) {
            previous_scale[row] = scale;
            row_sum[row] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i))
                continue;
            auto index = running.get_multidimensional_index(i);
            running[i] *= previous_scale[index[1]];
        }
        device bfloat *tile_v = v + ulong(tile) * N * v_stride;
        auto vt = tensor(tile_v, dextents<int, 2>{D, N},
                         array<int, 2>{1, v_stride});
        auto v0 = vt.template slice<D, N>(0, 0);
        pv.run(p0, v0, running);
    }

    // A tile whose extent ends at the last row, so rows past it are not stored.
    auto converted = pv.template get_destination_cooperative_tensor<
        decltype(p0), decltype(first_v0), bfloat>();
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i))
            continue;
        auto index = running.get_multidimensional_index(i);
        converted[i] = bfloat(running[i] / row_sum[index[1]]);
    }
    auto ot = tensor(out, dextents<int, 2>{D, int(last_row + 1 - query_start)},
                     array<int, 2>{1, int(params.output_row_stride)});
    converted.store(ot);
}

// The softmax in the lanes where matmul2d leaves the scores (MatmulLaneQuads: Apple10 and Apple11). Grid
// {ceil(rows / 64), heads} of 128 threads, 16 rows a simdgroup.
template <ushort D>
kernel void dense_attention_lanes(
    device bfloat *queries [[buffer(0)]],
    device bfloat *keys [[buffer(1)]],
    device bfloat *values [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    constant DenseAttentionParams &params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort simd_group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    using Lanes = MatmulLaneQuads;
    using Few = vec<float, Lanes::Run>;
    constexpr ushort Simdgroups = SPLASH_DENSE_ATTENTION_LANE_THREADS / 32;
    constexpr ushort M = SPLASH_DENSE_ATTENTION_LANE_ROWS / Simdgroups,
                     N = SPLASH_DENSE_ATTENTION_LANE_KEYS;
    constexpr ushort DQ = splash_dense_attention_padded(D);
    // A lane holds rows y and y + 8, and of each a run of four elements in every 16.
    constexpr ushort OwnRows = M / 8, KeyRuns = N / Lanes::Stride,
                     ValueRuns = DQ / Lanes::Stride;
    static_assert(M == 16 && D % Lanes::Run == 0, "whole runs of a row");
    alignas(16) threadgroup bfloat probabilities[Simdgroups * M * N];

    // Simdgroups past the rows repeat the last ones, unstored: each must reach the barriers.
    const uint first = (group.x * Simdgroups + simd_group) * M,
               read = min(first, (params.rows - 1) / M * M);
    const uint head = group.y;
    const ushort2 at = Lanes::at(lane);
    auto query_rows = tensor(
        queries + ulong(head) * params.query_head_stride +
            ulong(read) * params.query_row_stride,
        extents<int, DQ, M>(), array<int, 2>{1, int(params.query_row_stride)});
    const auto key_tile = [&](uint key) __attribute__((always_inline)) {
        return tensor(keys + ulong(head) * params.key_head_stride +
                          ulong(key) * params.key_row_stride,
                      extents<int, DQ, N>(),
                      array<int, 2>{1, int(params.key_row_stride)});
    };
    const auto value_tile = [&](uint key) __attribute__((always_inline)) {
        return tensor(values + ulong(head) * params.value_head_stride +
                          ulong(key) * params.value_row_stride,
                      extents<int, D, N>(),
                      array<int, 2>{1, int(params.value_row_stride)});
    };
    threadgroup bfloat *own = probabilities + simd_group * (M * N);
    auto weights = tensor(own, extents<int, N, M>(), array<int, 2>{1, N});
    constexpr auto qk_descriptor =
        matmul2d_descriptor(M, N, DQ, false, true, false);
    constexpr auto pv_descriptor = matmul2d_descriptor(
        M, D, N, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_descriptor, execution_simdgroup> qk;
    matmul2d<pv_descriptor, execution_simdgroup> pv;
    auto running = pv.template get_destination_cooperative_tensor<
        decltype(weights), decltype(value_tile(0)), float>();
    const auto scale_row = [&](ushort r, float factor)
        __attribute__((always_inline)) {
#pragma unroll
        for (ushort j = 0; j < ValueRuns; ++j)
#pragma unroll
            for (ushort i = 0; i < Lanes::Run; ++i)
                running[Lanes::element(r, j, ValueRuns) + i] *= factor;
    };
#pragma unroll
    for (ushort e = 0; e < Lanes::elements(OwnRows, ValueRuns); ++e)
        running[e] = 0.0f;
    // Scores in powers of two, each row's against the largest so far.
    const float unit = params.scale * SplashLog2E;
    float largest[OwnRows], sums[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
        largest[r] = -INFINITY;
        sums[r] = 0.0f;
    }

    for (uint key = 0; key < params.rows; key += N) {
        // Together the simdgroups read keys and values that the cache still holds.
        if (key % (4 * N) == 0)
            threadgroup_barrier(mem_flags::mem_none);
        auto tile_keys = key_tile(key);
        auto scores = qk.template get_destination_cooperative_tensor<
            decltype(query_rows), decltype(tile_keys), float>();
        qk.run(query_rows, tile_keys, scores);
        const auto run = [&](ushort r, ushort j)
            __attribute__((always_inline)) {
            const ushort e = Lanes::element(r, j, KeyRuns);
            return Few(scores[e], scores[e + 1], scores[e + 2], scores[e + 3]);
        };
        if (params.rows - key < N) {
#pragma unroll
            for (ushort j = 0; j < KeyRuns; ++j)
#pragma unroll
                for (ushort i = 0; i < Lanes::Run; ++i)
                    if (key + at.x + Lanes::Stride * j + i >= params.rows)
#pragma unroll
                        for (ushort r = 0; r < OwnRows; ++r)
                            scores[Lanes::element(r, j, KeyRuns) + i] =
                                -INFINITY;
        }
        // Key 0 of every tile is a row's, so each maximum is finite from the first tile on.
        float next[OwnRows];
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
            Few top = run(r, 0);
#pragma unroll
            for (ushort j = 1; j < KeyRuns; ++j)
                top = max(top, run(r, j));
            next[r] = max(largest[r],
                          unit * matmul_row_max(max(max(top.x, top.y),
                                                    max(top.z, top.w))));
        }
        if (simd_any(next[0] > largest[0] || next[1] > largest[1])) {
#pragma unroll
            for (ushort r = 0; r < OwnRows; ++r) {
                const float factor = fast::exp2(largest[r] - next[r]);
                scale_row(r, factor);
                sums[r] *= factor;
                largest[r] = next[r];
            }
        }
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
            Few added(0.0f);
#pragma unroll
            for (ushort j = 0; j < KeyRuns; ++j) {
                const Few weight = fast::exp2(
                    fma(run(r, j), Few(unit), Few(-largest[r])));
                added += weight;
                *reinterpret_cast<threadgroup vec<bfloat, Lanes::Run> *>(
                    own + (at.y + 8 * r) * N + at.x + Lanes::Stride * j) =
                    vec<bfloat, Lanes::Run>(weight);
            }
            sums[r] +=
                matmul_row_sum(added.x + added.y + added.z + added.w);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto tile_values = value_tile(key);
        pv.run(weights, tile_values, running);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device bfloat *out = output + ulong(head) * params.output_head_stride;
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
        const uint row = first + at.y + 8 * r;
        if (row >= params.rows)
            continue;
        scale_row(r, 1.0f / sums[r]);
#pragma unroll
        for (ushort j = 0; j < ValueRuns; ++j) {
            const ushort column = at.x + Lanes::Stride * j,
                         e = Lanes::element(r, j, ValueRuns);
            if (column < D)
                *reinterpret_cast<device vec<bfloat, Lanes::Run> *>(
                    out + ulong(row) * params.output_row_stride + column) =
                    vec<bfloat, Lanes::Run>(Few(running[e], running[e + 1],
                                                running[e + 2], running[e + 3]));
        }
    }
}

#define DENSE_ATTENTION_KERNEL(dimensions)                                    \
template [[host_name("dense_attention_" #dimensions)]] kernel void            \
dense_attention<dimensions>(device bfloat *, device bfloat *, device bfloat *, \
                            device bfloat *, constant DenseAttentionParams &, \
                            uint2, uint);                                     \
template [[host_name("dense_attention_lanes_" #dimensions)]] kernel void      \
dense_attention_lanes<dimensions>(device bfloat *, device bfloat *,           \
                                  device bfloat *, device bfloat *,           \
                                  constant DenseAttentionParams &, uint2,     \
                                  ushort, ushort);

// Qwen3.5's vision tower's heads of 72, Inkling 2's of 64, Muse Glimmer 1.5's of 96; Cohere Transcribe
// 2's encoder heads of 96 (Nano) and 160 (2B), and its decoder's of 128.
DENSE_ATTENTION_KERNEL(64)
DENSE_ATTENTION_KERNEL(72)
DENSE_ATTENTION_KERNEL(96)
DENSE_ATTENTION_KERNEL(128)
DENSE_ATTENTION_KERNEL(160)
