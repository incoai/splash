// Flash attention of a sequence over its own keys (ops/DenseAttention.hpp):
// every head its own keys and values, each row every key of the sequence
// (metal/abi/DenseAttention.h). Grid: {ceil(rows / 32), heads} of 128
// threads, the query rows and threads of metal/abi/DenseAttention.h.
// Queries and keys hold each head's D dimensions padded with zeros to DQ
// (splash_dense_attention_padded). A threadgroup reads whole 128-key tiles
// up to the one that holds the sequence's last key, and masks the keys past
// it.
//
// A threadgroup takes 32 query rows on four simdgroups and 24.25 KiB of
// threadgroup memory, which keeps several resident per core. Scores, bf16
// probabilities and the row statistics each have their own storage, so a
// key tile needs two barriers: one before the softmax reads its scores and
// one before PV reads its probabilities. The next tile stores its scores
// past the second, and writes its probabilities past its first, which no
// thread reaches before finishing this tile's PV. PV accumulates into the
// running output, which each tile first rescales by its rows' maximum
// change, so one M x D fp32 cooperative tensor is live.

#include "metal/abi/DenseAttention.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// 稠密多头注意力线程组共享内存布局（按瓦片大小 M×N 参数化）。
template <ushort M, ushort N>
struct DenseAttentionScratch {
    alignas(16) float score_storage[M * N];
    alignas(16) bfloat probabilities[M * N];
    float row_sum[M];
    float previous_scale[M];
    uint any_rescale;
};

// 功能：稠密多头自注意力（FlashAttention 风格）通用分块内核主体，支持 (M=32,N=128) 与 (M=64,N=64) 瓦片。
//      使用 log2 预缩放 + 原生单指令 fast::exp2、内部满瓦片无掩码快路径、首块与全 1 缩放跳过 rescale。
// 参数：D 头维度（64 或 72）；M 查询行块大小；N 键值列块大小；Threads 线程组线程数；
//      queries/keys/values/output/params/group/thread_index/scratch 标准注意力输入输出、线程坐标与共享暂存区。
// 返回值：无（归一化后的 BF16 注意力输出写入 output）。
template <ushort D, ushort M, ushort N, ushort Threads>
inline void dense_attention_body(
    device bfloat *queries,
    device bfloat *keys,
    device bfloat *values,
    device bfloat *output,
    constant DenseAttentionParams &params,
    uint2 group,
    uint thread_index,
    threadgroup DenseAttentionScratch<M, N> &scratch)
{
    constexpr ushort DQ = splash_dense_attention_padded(D);
    constexpr ushort Simdgroups = Threads / 32;
    // Four lanes own one row, four consecutive keys of every 16, so the row
    // maximum and sum are two xor shuffles and scores and probabilities move
    // as vectors.
    constexpr ushort LanesPerRow = Threads / M;
    constexpr ushort Runs = N / (LanesPerRow * 4);
    static_assert(Simdgroups * 32 == Threads && LanesPerRow * M == Threads,
                  "whole simdgroups whose lanes own whole rows");
    static_assert(LanesPerRow == 4, "two xor shuffles reduce a row");
    threadgroup float *score_storage = scratch.score_storage;
    threadgroup bfloat *probabilities = scratch.probabilities;
    threadgroup float *row_sum = scratch.row_sum;
    threadgroup float *previous_scale = scratch.previous_scale;
    const ushort row = thread_index / LanesPerRow;
    const ushort part = thread_index % LanesPerRow;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const uint head = group.y;
    const uint query_start = group.x * M;
    if (query_start >= params.rows)
        return;
    const uint last_row = min(query_start + M, params.rows) - 1;
    const int valid_q = int(last_row + 1 - query_start);
    const uint end_tile = (params.rows + N - 1) / N;
    const float log2_scale = params.scale * 1.4426950408889634f;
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
    // Every loop over the output touches its valid elements alone: a
    // padding element's coordinates need not name a row of the statistics
    // (Apple10 lays 72 columns out over 96).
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
        if (thread_index == 0)
            scratch.any_rescale = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Keys at or past `limit` lie past the sequence and are masked.
        const int limit = int(params.rows) - int(tile * N);
        float4 logits[Runs];
        float tile_max = -INFINITY;
        if (limit >= int(N)) {
#pragma unroll
            for (ushort r = 0; r < Runs; ++r) {
                const float4 score = row_scores[r * LanesPerRow + part] * log2_scale;
                logits[r] = score;
                tile_max = max(tile_max, max(max(score.x, score.y), max(score.z, score.w)));
            }
        } else {
#pragma unroll
            for (ushort r = 0; r < Runs; ++r) {
                const ushort run = r * LanesPerRow + part;
                const float4 score = row_scores[run] * log2_scale;
                const int key0 = int(run * 4);
                float4 masked;
                masked.x = key0 + 0 < limit ? score.x : -INFINITY;
                masked.y = key0 + 1 < limit ? score.y : -INFINITY;
                masked.z = key0 + 2 < limit ? score.z : -INFINITY;
                masked.w = key0 + 3 < limit ? score.w : -INFINITY;
                logits[r] = masked;
                tile_max = max(tile_max, max(max(masked.x, masked.y), max(masked.z, masked.w)));
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        // Key 0 of every tile lies below `limit`, so each row's maximum is
        // finite from the first tile on.
        const float next_max = max(running_max, tile_max);
        const float scale = tile == 0 ? 0.0f : fast::exp2(running_max - next_max);
        float tile_sum = 0.0f;
#pragma unroll
        for (ushort r = 0; r < Runs; ++r) {
            const float4 exponents = fast::exp2(logits[r] - next_max);
            tile_sum += (exponents.x + exponents.y) + (exponents.z + exponents.w);
            row_probabilities[r * LanesPerRow + part] = bfloat4(exponents);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * scale + tile_sum;
        running_max = next_max;
        if (part == 0) {
            previous_scale[row] = scale;
            row_sum[row] = running_sum;
            if (tile > 0 && scale != 1.0f)
                scratch.any_rescale = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tile > 0 && scratch.any_rescale != 0u) {
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (!running.is_valid_element(i))
                    continue;
                auto index = running.get_multidimensional_index(i);
                running[i] *= previous_scale[index[1]];
            }
        }
        device bfloat *tile_v = v + ulong(tile) * N * v_stride;
        auto vt = tensor(tile_v, dextents<int, 2>{D, N},
                         array<int, 2>{1, v_stride});
        auto v0 = vt.template slice<D, N>(0, 0);
        pv.run(p0, v0, running);
    }

    // The rows of the sequence, normalized, stored as one bf16 tile whose
    // extent ends at the last row, so rows past it are not stored: element
    // by element, the stores took 5% more of an M5 Max's attention of 1536
    // patches.
    auto converted = pv.template get_destination_cooperative_tensor<
        decltype(p0), decltype(first_v0), bfloat>();
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i))
            continue;
        auto index = running.get_multidimensional_index(i);
        converted[i] = bfloat(running[i] / row_sum[index[1]]);
    }
    auto ot = tensor(out, dextents<int, 2>{D, valid_q},
                     array<int, 2>{1, int(params.output_row_stride)});
    converted.store(ot);
}

// dense_attention_{D}: heads of D dimensions (M=32, N=128, 128 threads).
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
    threadgroup DenseAttentionScratch<SPLASH_DENSE_ATTENTION_ROWS, SPLASH_DENSE_ATTENTION_KEYS> scratch;
    dense_attention_body<D, SPLASH_DENSE_ATTENTION_ROWS, SPLASH_DENSE_ATTENTION_KEYS,
                         SPLASH_DENSE_ATTENTION_THREADS>(queries, keys, values, output, params, group, thread_index,
                                                         scratch);
}

// 功能：64 维多头宽查询瓦片稠密注意力核（M=64, N=64, 256 线程 / 8 simdgroups），将 K/V 显存读取量减半。
// 参数：queries/keys/values/output/params/group/thread_index 见 dense_attention_body。
// 返回值：无。
kernel void dense_attention_64_m64(
    device bfloat *queries [[buffer(0)]],
    device bfloat *keys [[buffer(1)]],
    device bfloat *values [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    constant DenseAttentionParams &params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    threadgroup DenseAttentionScratch<64, 64> scratch;
    dense_attention_body<64, 64, 64, 256>(queries, keys, values, output, params, group, thread_index, scratch);
}

#define DENSE_ATTENTION_KERNEL(dimensions)                                    \
template [[host_name("dense_attention_" #dimensions)]] kernel void            \
dense_attention<dimensions>(device bfloat *, device bfloat *, device bfloat *, \
                            device bfloat *, constant DenseAttentionParams &, \
                            uint2, uint);

// Qwen3.5's vision tower's heads of 72, Inkling 2's of 64.
DENSE_ATTENTION_KERNEL(72)
DENSE_ATTENTION_KERNEL(64)
