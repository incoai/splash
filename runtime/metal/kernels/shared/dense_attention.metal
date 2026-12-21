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

// dense_attention_{D}: heads of D dimensions.
//
// Each threadgroup takes 32 query rows on four simdgroups over 128-key tiles.
// Softmax runs in base-2 (scale * log2(e) + fast::exp2 + fma) with lazy
// online rescaling (threshold 8 in log2 units, so probabilities stay <= 256
// and the scale factor 2^(running_max) cancels identically in running / sum).
// This keeps `running` untouched inside Apple10's matrix registers on tiles
// whose maximum stays within 8 log2 units of running_max, and restricts
// rescaling to threads whose own rows in `running` actually grew.
//
// For D > 64 (Qwen's 72-dim heads, whose cooperative output pads to 96),
// scores and probabilities share a single 16.000 KiB buffer in-place (row r's
// 128 bf16 probabilities occupy the first half of row r's 128-float slice and
// row/simdgroup statistics occupy the unused second half), increasing core
// occupancy. For D <= 64 (Inkling's 64-dim heads), separate score and
// probability tiles avoid the third barrier per key tile.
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
    constexpr ushort Simdgroups = SPLASH_DENSE_ATTENTION_THREADS / 32;
    constexpr bool InPlace = (D > 64);
    // Four lanes own one row, four consecutive keys of every 16, so the row
    // maximum and sum are two xor shuffles and scores and probabilities move
    // as vectors.
    constexpr ushort LanesPerRow = Simdgroups * 32 / M;
    constexpr ushort Runs = N / (LanesPerRow * 4);
    constexpr ushort RowsPerSg = M / Simdgroups;
    constexpr float kLazyThreshold = 8.0f;
    static_assert(Simdgroups * 32 == SPLASH_DENSE_ATTENTION_THREADS &&
                      LanesPerRow * M == Simdgroups * 32,
                  "whole simdgroups whose lanes own whole rows");
    static_assert(LanesPerRow == 4, "two xor shuffles reduce a row");
    static_assert(!InPlace || (M == 32 && N == 128 && Simdgroups == 4),
                  "in-place statistics layout assumes 32x128 on 4 simdgroups");

    struct SeparateStorage {
        alignas(16) float scores[M * N];
        alignas(16) bfloat probs[M * N];
        float row_inv_sum[M];
        float previous_scale[M];
        uint sg_bits[Simdgroups];
    };
    struct InPlaceStorage {
        // Exactly 16,384 bytes (16.000 KiB): row r's 128 floats hold scores
        // first, then its 128 bf16 probs in [0..64) floats and disjoint
        // bank-conflict-free stats in [64..128) floats:
        //   scale:   row * 128 + 64 + row         (64..95)
        //   inv_sum: row * 128 + 96 + (row & 15)  (96..111)
        //   sg_bits: (sg * 8) * 128 + 120 + sg    (120..123, writer's own sg)
        alignas(16) float shared[M * N];
    };
    threadgroup conditional_t<InPlace, InPlaceStorage, SeparateStorage> tg;

    const ushort row = thread_index / LanesPerRow;
    const ushort part = thread_index % LanesPerRow;
    const ushort sg = thread_index / 32;
    const ushort lane = thread_index % 32;
    const ushort swiz = row & 7u;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const uint head = group.y;
    const uint query_start = group.x * M;
    const uint last_row = min(query_start + M, params.rows) - 1;
    const uint full_tiles = params.rows / N;
    const uint end_tile = (params.rows + N - 1) / N;
    const float scale_log2 = params.scale * M_LOG2E_F;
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

    threadgroup float *scores_ptr = nullptr;
    threadgroup bfloat *probs_ptr = nullptr;
    constexpr int prob_stride = InPlace ? 2 * N : N;
    if constexpr (InPlace) {
        scores_ptr = tg.shared;
        probs_ptr = reinterpret_cast<threadgroup bfloat *>(tg.shared);
    } else {
        scores_ptr = tg.scores;
        probs_ptr = tg.probs;
    }
    auto pt = tensor(probs_ptr, dextents<int, 2>{N, M},
                     array<int, 2>{1, prob_stride});
    auto p0 = pt.template slice<N, M>(0, 0);
    auto st = tensor(scores_ptr, dextents<int, 2>{N, M},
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
    uint my_row_mask = 0;
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
            auto index = running.get_multidimensional_index(i);
            my_row_mask |= (1u << index[1]);
        }
    }
    threadgroup const float4 *row_scores =
        reinterpret_cast<threadgroup const float4 *>(scores_ptr + row * N);
    threadgroup bfloat4 *row_probabilities =
        reinterpret_cast<threadgroup bfloat4 *>(probs_ptr + row * prob_stride);
    for (uint tile = 0; tile < end_tile; ++tile) {
        device bfloat *tile_k = k + ulong(tile) * N * k_stride;
        auto kt = tensor(tile_k, dextents<int, 2>{DQ, N},
                         array<int, 2>{1, k_stride});
        auto k0 = kt.template slice<DQ, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<
            decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        if constexpr (InPlace) {
            if (tile > 0)
                threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 raw_v[Runs];
        float raw_max = -INFINITY;
        if (tile < full_tiles) {
            #pragma unroll
            for (ushort r = 0; r < Runs; ++r) {
                const ushort rr = r ^ swiz;
                const float4 score = row_scores[rr * LanesPerRow + part];
                raw_v[r] = score;
                raw_max = max(raw_max, max(max(score[0], score[1]),
                                           max(score[2], score[3])));
            }
        } else {
            // Keys at or past `limit` lie past the sequence and are masked.
            const int limit = int(params.rows) - int(tile * N);
            #pragma unroll
            for (ushort r = 0; r < Runs; ++r) {
                const ushort rr = r ^ swiz;
                const ushort run = rr * LanesPerRow + part;
                float4 score = row_scores[run];
                for (ushort j = 0; j < 4; ++j) {
                    if (int(run * 4 + j) >= limit)
                        score[j] = -INFINITY;
                }
                raw_v[r] = score;
                raw_max = max(raw_max, max(max(score[0], score[1]),
                                           max(score[2], score[3])));
            }
        }
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 1));
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 2));
        if constexpr (InPlace)
            simdgroup_barrier(mem_flags::mem_threadgroup);

        // Key 0 of every tile lies below `limit`, so each row's maximum is
        // finite from the first tile on.
        const float tile_max = raw_max * scale_log2;
        float next_max;
        bool grew;
        if (tile == 0) {
            next_max = tile_max;
            grew = false;
        } else if (tile_max > running_max + kLazyThreshold) {
            next_max = tile_max;
            grew = true;
        } else {
            next_max = running_max;
            grew = false;
        }
        const float scale = grew ? fast::exp2(running_max - next_max) : 1.0f;
        const float neg_max = -next_max;
        float tile_sum = 0.0f;
        #pragma unroll
        for (ushort r = 0; r < Runs; ++r) {
            const ushort rr = r ^ swiz;
            const float4 exponents = fast::exp2(fma(raw_v[r], scale_log2, neg_max));
            tile_sum += (exponents[0] + exponents[1]) +
                        (exponents[2] + exponents[3]);
            row_probabilities[rr * LanesPerRow + part] = bfloat4(exponents);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * scale + tile_sum;
        running_max = next_max;
        const uint bit = (part == 0 && grew) ? (1u << row) : 0u;
        const uint sg_bits = simd_or(bit);
        if constexpr (InPlace) {
            if (part == 0) {
                tg.shared[row * N + 64 + row] = scale;
                if (tile + 1 == end_tile)
                    tg.shared[row * N + 96 + (row & 15)] = 1.0f / running_sum;
            }
            if (lane == 0)
                tg.shared[(sg * RowsPerSg) * N + 120 + sg] =
                    as_type<float>(sg_bits);
        } else {
            if (part == 0) {
                tg.previous_scale[row] = scale;
                if (tile + 1 == end_tile)
                    tg.row_inv_sum[row] = 1.0f / running_sum;
            }
            if (lane == 0)
                tg.sg_bits[sg] = sg_bits;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint mask = 0;
        if constexpr (InPlace) {
            #pragma unroll
            for (ushort s = 0; s < Simdgroups; ++s)
                mask |= as_type<uint>(tg.shared[(s * RowsPerSg) * N + 120 + s]);
        } else {
            #pragma unroll
            for (ushort s = 0; s < Simdgroups; ++s)
                mask |= tg.sg_bits[s];
        }
        if ((mask & my_row_mask) != 0) {
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (!running.is_valid_element(i))
                    continue;
                auto index = running.get_multidimensional_index(i);
                float row_scale;
                if constexpr (InPlace)
                    row_scale = tg.shared[index[1] * N + 64 + index[1]];
                else
                    row_scale = tg.previous_scale[index[1]];
                running[i] *= row_scale;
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
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i))
            continue;
        auto index = running.get_multidimensional_index(i);
        float inv_sum;
        if constexpr (InPlace)
            inv_sum = tg.shared[index[1] * N + 96 + (index[1] & 15)];
        else
            inv_sum = tg.row_inv_sum[index[1]];
        converted[i] = bfloat(running[i] * inv_sum);
    }
    auto ot = tensor(out, dextents<int, 2>{D, int(last_row + 1 - query_start)},
                     array<int, 2>{1, int(params.output_row_stride)});
    converted.store(ot);
}

#define DENSE_ATTENTION_KERNEL(dimensions)                                    \
template [[host_name("dense_attention_" #dimensions)]] kernel void            \
dense_attention<dimensions>(device bfloat *, device bfloat *, device bfloat *, \
                            device bfloat *, constant DenseAttentionParams &, \
                            uint2, uint);

// Qwen3.5's vision tower's heads of 72, Inkling 2's of 64, Muse Glimmer 1.5's of 96.
DENSE_ATTENTION_KERNEL(72)
DENSE_ATTENTION_KERNEL(64)
DENSE_ATTENTION_KERNEL(96)
