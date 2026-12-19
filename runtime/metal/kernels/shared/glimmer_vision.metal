// Kernels of Muse Glimmer's vision tower (ops::GlimmerVision): pixel
// patchify, the position table's resample and the 2D RoPE tables,
// LayerNorms of epsilon 1e-5, QKV preparation, the windowed or full
// non-causal flash attention of 96-dimensional heads, and the output rows'
// gather and RMS norm. Its projections are the dense
// projections' (shared/dense_linear.metal), whose shapes Glimmer's widths fit.
//
// Token order is window-major: the grid's 32x32 windows (the last row and
// column of them partial when a side is not a multiple of 32) follow
// row-major, and within a window its 2x2 merge blocks row-major, the four
// patches of a block in raster order. A window attention then reads one
// contiguous run of keys, and the four rows of a merged token are
// consecutive, so the adapter reads the normalized rows as merged rows of
// [patch][channel] (its weight's columns are permuted to match at
// preparation). Only the output rows go back to raster order of the merged
// grid.

#include "metal/abi/GlimmerVision.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant ushort kGlimmerHeadDim = 96;
constant ushort kGlimmerHidden = 1536;
constant ushort kGlimmerPatch = 14;
constant ushort kGlimmerMerge = 2;
// Two frames of RGB patches, [frame, channel, patch-row, patch-col], each a
// copy of the one frame; padded with zeros to the GEMM's 128-wide K chunks.
constant ushort kGlimmerPatchDim = 1176;
constant ushort kGlimmerPaddedPatchDim = 1280;
constant ushort kGlimmerGridSide = 32;   // the learned position table, 32 x 32
constant ushort kGlimmerWindow = SPLASH_GLIMMER_VISION_WINDOW;
constant float kGlimmerRopeTheta = 10000.0f;

// The window of window-major token `token`: its first token, and one past
// its last.
inline uint2 glimmer_window(uint token, uint grid_height, uint grid_width) {
    const uint band = kGlimmerWindow * grid_width;
    const uint window_row = token / band;
    const uint rows = min(uint(kGlimmerWindow), grid_height - window_row * kGlimmerWindow);
    const uint window_col = (token - window_row * band) / (kGlimmerWindow * rows);
    const uint cols = min(uint(kGlimmerWindow), grid_width - window_col * kGlimmerWindow);
    const uint start = window_row * band + window_col * kGlimmerWindow * rows;
    return uint2(start, start + rows * cols);
}

// The (row, col) of window-major token `token` in the grid.
inline uint2 glimmer_patch_position(uint token, uint grid_height, uint grid_width) {
    const uint band = kGlimmerWindow * grid_width;
    const uint window_row = token / band;
    const uint rows = min(uint(kGlimmerWindow), grid_height - window_row * kGlimmerWindow);
    const uint within_band = token - window_row * band;
    const uint window_col = within_band / (kGlimmerWindow * rows);
    const uint cols = min(uint(kGlimmerWindow), grid_width - window_col * kGlimmerWindow);
    const uint within = within_band - window_col * kGlimmerWindow * rows;
    const uint blocks_across = cols / kGlimmerMerge;
    const uint block = within / (kGlimmerMerge * kGlimmerMerge);
    const uint inner = within % (kGlimmerMerge * kGlimmerMerge);
    return uint2(window_row * kGlimmerWindow + (block / blocks_across) * kGlimmerMerge + inner / kGlimmerMerge,
                 window_col * kGlimmerWindow + (block % blocks_across) * kGlimmerMerge + inner % kGlimmerMerge);
}

// The window-major index of the first patch of merged token `merged`, which
// is raster order over the merged grid.
inline uint glimmer_merged_token(uint merged, uint grid_height, uint grid_width) {
    const uint merged_width = grid_width / kGlimmerMerge;
    const uint row = (merged / merged_width) * kGlimmerMerge;
    const uint col = (merged % merged_width) * kGlimmerMerge;
    const uint window_row = row / kGlimmerWindow, window_col = col / kGlimmerWindow;
    const uint rows = min(uint(kGlimmerWindow), grid_height - window_row * kGlimmerWindow);
    const uint cols = min(uint(kGlimmerWindow), grid_width - window_col * kGlimmerWindow);
    const uint block_row = (row % kGlimmerWindow) / kGlimmerMerge;
    const uint block_col = (col % kGlimmerWindow) / kGlimmerMerge;
    return window_row * kGlimmerWindow * grid_width + window_col * kGlimmerWindow * rows +
           (block_row * (cols / kGlimmerMerge) + block_col) * kGlimmerMerge * kGlimmerMerge;
}

// Patchify: uint8 RGB pixels (H, W, 3) -> bf16 patch rows (tokens, 1280) in
// window-major order, mean 0.5 / std 0.5, the frame repeated; the padding
// columns are written as zeros.
kernel void glimmer_vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device bfloat *patches [[buffer(1)]],
    constant GlimmerVisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const uint2 position = glimmer_patch_position(token, params.grid_height, params.grid_width);
    const uint image_width = params.grid_width * kGlimmerPatch;
    device bfloat *row = patches + ulong(token) * kGlimmerPaddedPatchDim;
    constexpr uint frame = 3 * kGlimmerPatch * kGlimmerPatch;
    for (uint feature = thread_index; feature < kGlimmerPaddedPatchDim; feature += 256) {
        if (feature >= kGlimmerPatchDim) {
            row[feature] = bfloat(0.0f);
            continue;
        }
        const uint within = feature % frame;
        const uint channel = within / (kGlimmerPatch * kGlimmerPatch);
        const uint pixel_row = within / kGlimmerPatch % kGlimmerPatch;
        const uint pixel_col = within % kGlimmerPatch;
        const ulong pixel = (ulong(position.x * kGlimmerPatch + pixel_row) * image_width +
                             position.y * kGlimmerPatch + pixel_col) * 3 + channel;
        row[feature] = bfloat(float(pixels[pixel]) * (1.0f / 127.5f) - 1.0f);
    }
}

// The two taps along one side of the grid and their weights: the table's
// cells around the half-pixel center of cell `index` of `size`, a tap
// outside the table weighing nothing, as in the reference patch embedding.
inline void glimmer_bilinear_taps(uint index, uint size, thread uint *tap, thread float *weight) {
    const float source = (float(index) + 0.5f) * (float(kGlimmerGridSide) / float(size)) - 0.5f;
    const float lower = floor(source);
    const float fraction = source - lower;
    for (uint offset = 0; offset < 2; ++offset) {
        const int cell = int(lower) + int(offset);
        const bool inside = cell >= 0 && cell < int(kGlimmerGridSide);
        tap[offset] = uint(clamp(cell, 0, int(kGlimmerGridSide) - 1));
        weight[offset] = inside ? (offset ? fraction : 1.0f - fraction) : 0.0f;
    }
}

// Grid-derived inputs: the fp32 residual rows the patch embedding adds to,
// the position table resampled to the grid, and the RoPE tables of the
// 1-indexed (column, row) of each patch, 24 frequencies each, the angles of a
// head [column, row, column, row]. Padding rows start each image from zero.
kernel void glimmer_vision_prepare_positions(
    device const bfloat *table [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device float *rope_cos [[buffer(2)]],
    device float *rope_sin [[buffer(3)]],
    constant GlimmerVisionGridParams &params [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device float *out = hidden + ulong(token) * kGlimmerHidden;
    if (token >= params.tokens) {
        for (uint dim = thread_index; dim < kGlimmerHidden; dim += 256)
            out[dim] = 0.0f;
        return;
    }
    const uint2 position = glimmer_patch_position(token, params.grid_height, params.grid_width);
    uint row_taps[2], col_taps[2];
    float row_weights[2], col_weights[2];
    glimmer_bilinear_taps(position.x, params.grid_height, row_taps, row_weights);
    glimmer_bilinear_taps(position.y, params.grid_width, col_taps, col_weights);
    for (uint dim = thread_index; dim < kGlimmerHidden; dim += 256) {
        float blended = 0.0f;
        for (uint h = 0; h < 2; ++h)
            for (uint w = 0; w < 2; ++w)
                blended += row_weights[h] * col_weights[w] *
                           float(table[(ulong(row_taps[h]) * kGlimmerGridSide + col_taps[w]) * kGlimmerHidden + dim]);
        out[dim] = blended;
    }
    if (thread_index < kGlimmerHeadDim) {
        constexpr uint frequencies = kGlimmerHeadDim / 4;  // 24
        const uint frequency = thread_index % frequencies;
        const bool along_rows = (thread_index / frequencies) & 1;
        const float inverse =
            1.0f / precise::pow(kGlimmerRopeTheta, float(2 * frequency) / float(kGlimmerHeadDim / 2));
        const float angle = float((along_rows ? position.x : position.y) + 1) * inverse;
        rope_cos[ulong(token) * kGlimmerHeadDim + thread_index] = precise::cos(angle);
        rope_sin[ulong(token) * kGlimmerHeadDim + thread_index] = precise::sin(angle);
    }
}

// QKV preparation: RoPE on Q and K (rotate-half over the whole head), scatter
// into per-head layouts. Q, K: (heads, padded_tokens, 96); V: (heads,
// key_tile, 128, 96). Padded tokens are written as zeros so whole 128-key
// tiles are readable and finite under the softmax mask.
kernel void glimmer_vision_qkv_prepare(
    device const bfloat *qkv [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    device bfloat *queries [[buffer(3)]],
    device bfloat *keys [[buffer(4)]],
    device bfloat *values [[buffer(5)]],
    constant GlimmerVisionGridParams &params [[buffer(6)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    constexpr ushort half_dim = kGlimmerHeadDim / 2;
    const bool valid = token < params.tokens;
    device const bfloat *row = qkv + ulong(token) * 3 * kGlimmerHidden;
    device const float *cos_row = rope_cos + ulong(token) * kGlimmerHeadDim;
    device const float *sin_row = rope_sin + ulong(token) * kGlimmerHeadDim;
    const uint key_tile = token / 128, within = token % 128;
    const uint tiles = params.padded_tokens / 128;
    for (uint index = thread_index; index < kGlimmerHidden; index += 256) {
        const uint head = index / kGlimmerHeadDim;
        const uint dim = index % kGlimmerHeadDim;
        const ulong plane = (ulong(head) * params.padded_tokens + token) * kGlimmerHeadDim + dim;
        const ulong value = (((ulong(head) * tiles + key_tile) * 128) + within) * kGlimmerHeadDim + dim;
        if (!valid) {
            queries[plane] = bfloat(0.0f);
            keys[plane] = bfloat(0.0f);
            values[value] = bfloat(0.0f);
            continue;
        }
        const uint rotated = head * kGlimmerHeadDim + (dim < half_dim ? dim + half_dim : dim - half_dim);
        const float sign = dim < half_dim ? -1.0f : 1.0f;
        const float cos_value = cos_row[dim], sin_value = sin_row[dim];
        queries[plane] = bfloat(float(row[index]) * cos_value + sign * float(row[rotated]) * sin_value);
        keys[plane] = bfloat(float(row[kGlimmerHidden + index]) * cos_value +
                             sign * float(row[kGlimmerHidden + rotated]) * sin_value);
        values[value] = row[2 * kGlimmerHidden + index];
    }
}

// Non-causal flash attention over the per-head layout, a row attending every
// token of the image or, for a window block, the tokens of its window: the
// structure of vision_attention (shared/vision.metal) on heads of 96, whose
// Q/K need no padding. A threadgroup's 32 rows read the key tiles that cover
// the union of their rows' keys, each row masking the keys outside its own;
// a row whose keys a tile does not reach keeps its running statistics.
// Grid: {ceil(tokens / 32), heads} of 128 threads. Output: (heads,
// padded_tokens, 96).
kernel void glimmer_vision_attention(
    device bfloat *queries [[buffer(0)]],
    device bfloat *keys [[buffer(1)]],
    device bfloat *values [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    constant GlimmerVisionAttentionParams &params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    constexpr ushort M = SPLASH_GLIMMER_VISION_ATTENTION_ROWS, N = 128, D = kGlimmerHeadDim;
    constexpr ushort Simdgroups = SPLASH_GLIMMER_VISION_ATTENTION_THREADS / 32;
    constexpr ushort LanesPerRow = Simdgroups * 32 / M;
    constexpr ushort Runs = N / (LanesPerRow * 4);
    static_assert(Simdgroups * 32 == SPLASH_GLIMMER_VISION_ATTENTION_THREADS && LanesPerRow * M == Simdgroups * 32,
                  "whole simdgroups whose lanes own whole rows");
    static_assert(LanesPerRow == 4, "two xor shuffles reduce a row");
    alignas(16) threadgroup float score_storage[M * N];
    alignas(16) threadgroup bfloat probabilities[M * N];
    threadgroup float row_sum[M];
    threadgroup float previous_scale[M];
    const ushort row = thread_index / LanesPerRow;
    const ushort part = thread_index % LanesPerRow;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const uint tokens = params.grid.tokens;
    const uint head = group.y;
    const uint query_start = group.x * M;
    // The keys of a row, of the threadgroup's first and last rows (a padding
    // row past the image takes the last token's), and of this lane's row.
    const auto keys_of = [&](uint token) {
        return params.windowed ? glimmer_window(min(token, tokens - 1), params.grid.grid_height,
                                                params.grid.grid_width)
                               : uint2(0, tokens);
    };
    const uint2 own = keys_of(query_start + row);
    const uint first_key = keys_of(query_start).x;
    const uint last_key = keys_of(query_start + M - 1).y;
    const ulong plane = ulong(head) * params.grid.padded_tokens * D;
    device bfloat *q = queries + plane + ulong(query_start) * D;
    device bfloat *k = keys + plane;
    device bfloat *v = values + plane;
    device bfloat *out = output + plane + ulong(query_start) * D;

    auto qt = tensor(q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    constexpr auto qk_descriptor = matmul2d_descriptor(M, N, D, false, true, false);
    matmul2d<qk_descriptor, execution_simdgroups<Simdgroups>> qk;
    auto q0 = qt.slice<D, M>(0, 0);

    auto pt = tensor(probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto p0 = pt.slice<N, M>(0, 0);
    auto st = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto s0 = st.slice<N, M>(0, 0);
    auto first_v = tensor(v, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto first_v0 = first_v.slice<D, N>(0, 0);
    constexpr auto pv_descriptor =
        matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_descriptor, execution_simdgroups<Simdgroups>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    // Only valid elements are touched: at 64, 96 or 128 columns a
    // cooperative tensor's capacity may hold elements that are not valid,
    // and writing them is undefined under shader validation.
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i))
            running[i] = 0.0f;
    }
    threadgroup const float4 *row_scores = reinterpret_cast<threadgroup const float4 *>(score_storage + row * N);
    threadgroup bfloat4 *row_probabilities = reinterpret_cast<threadgroup bfloat4 *>(probabilities + row * N);
    for (uint tile = first_key / N; tile * N < last_key; ++tile) {
        device bfloat *tile_k = k + ulong(tile) * N * D;
        auto kt = tensor(tile_k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto k0 = kt.slice<D, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The row's keys in this tile are [begin, end).
        const int begin = int(own.x) - int(tile * N), end = int(own.y) - int(tile * N);
        float logits[Runs * 4];
        float tile_max = -INFINITY;
        for (ushort r = 0; r < Runs; ++r) {
            const ushort run = r * LanesPerRow + part;
            const float4 score = row_scores[run] * params.scale;
            for (ushort j = 0; j < 4; ++j) {
                const int key = int(run * 4 + j);
                logits[r * 4 + j] = key >= begin && key < end ? score[j] : -INFINITY;
                tile_max = max(tile_max, logits[r * 4 + j]);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        const float next_max = max(running_max, tile_max);
        // A row none of whose keys it has read yet subtracts zero: its
        // exponents and its running sum stay zero, not NaN.
        const float shift = next_max == -INFINITY ? 0.0f : next_max;
        const float scale = fast::exp(running_max - shift);
        float tile_sum = 0.0f;
        for (ushort r = 0; r < Runs; ++r) {
            float4 exponents;
            for (ushort j = 0; j < 4; ++j) {
                exponents[j] = fast::exp(logits[r * 4 + j] - shift);
                tile_sum += exponents[j];
            }
            row_probabilities[r * LanesPerRow + part] = bfloat4(exponents);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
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
        device bfloat *tile_v = v + ulong(tile) * N * D;
        auto vt = tensor(tile_v, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto v0 = vt.slice<D, N>(0, 0);
        pv.run(p0, v0, running);
    }

    auto ot = tensor(out, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    auto converted = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), bfloat>();
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i))
            continue;
        auto index = running.get_multidimensional_index(i);
        converted[i] = bfloat(running[i] / row_sum[index[1]]);
    }
    converted.store(ot.slice<D, M>(0, 0));
}

// Gather the per-head attention output back to (tokens, 1536) rows.
kernel void glimmer_vision_attention_gather(
    device const bfloat *padded [[buffer(0)]],
    device bfloat *output [[buffer(1)]],
    constant GlimmerVisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device bfloat *row = output + ulong(token) * kGlimmerHidden;
    for (uint index = thread_index; index < kGlimmerHidden; index += 256) {
        const uint head = index / kGlimmerHeadDim;
        const uint dim = index % kGlimmerHeadDim;
        row[index] = padded[(ulong(head) * params.padded_tokens + token) * kGlimmerHeadDim + dim];
    }
}

// The output rows: merged token `group` (raster order of the merged grid)
// takes the projection's fp32 row of its window-major merged token, RMS
// normed without weight (perception_emb_norm), as bf16; the width is the
// language width.
kernel void glimmer_vision_output(
    device const float *projected [[buffer(0)]],
    device bfloat *embeddings [[buffer(1)]],
    constant GlimmerVisionOutputParams &params [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{
    threadgroup float reductions[8];
    const uint width = params.width;
    const uint source = glimmer_merged_token(group, params.grid.grid_height, params.grid.grid_width) /
                        (kGlimmerMerge * kGlimmerMerge);
    device const float *row = projected + ulong(source) * width;
    device bfloat *out = embeddings + ulong(group) * width;
    float squares = 0.0f;
    for (uint column = thread_index; column < width; column += 256)
        squares += row[column] * row[column];
    squares = simd_sum(squares);
    if (simd_lane == 0) reductions[simd_group] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (ushort i = 0; i < 8; ++i) total += reductions[i];
    const float inverse = rsqrt(total / float(width) + SPLASH_GLIMMER_VISION_NORM_EPSILON);
    for (uint column = thread_index; column < width; column += 256)
        out[column] = bfloat(row[column] * inverse);
}
