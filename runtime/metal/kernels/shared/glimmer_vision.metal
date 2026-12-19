// Muse Glimmer 1.5's vision tower's own kernels (ops/GlimmerVision.cpp): pixel
// patchify, the position rows with the rotary tables, the query, key and
// value preparation of its axial 2D RoPE, and the projector's output norm
// with the rows' return to raster order. Its projections, LayerNorms and
// attention are the shared dense operators (shared/dense_linear.metal,
// shared/normalization.metal, shared/dense_attention.metal).
//
// Token order: window-major. The tower attends within windows of 32x32
// patches on 37 of its 50 blocks, so every window's patches are consecutive
// rows, the windows in raster order (each band of 32 patch rows, left to
// right), and within a window spatial-merge-block-major (each group of four
// consecutive rows is one 2x2 unit, so the projector reads them as one row
// of four). Attention is non-causal and every row carries its own position,
// so the order inside a window changes nothing; the output kernel writes
// each merged token to its raster row.
//
// Activations between the fp32 residual stream's updates are IEEE half, not
// the other towers' bf16: the same bytes, three more bits of mantissa
// (ops/GlimmerVision.hpp). The position table and the embeddings are bf16.

#include "metal/abi/Vision.h"
#include <metal_stdlib>

using namespace metal;

constant ushort kGlimmerHeads = 16;
constant ushort kGlimmerHeadDim = 96;
constant ushort kGlimmerHidden = 1536;
constant ushort kGlimmerPatch = 14;
constant ushort kGlimmerMerge = 2;
constant ushort kGlimmerWindow = 32; // patches a side
// A patch's 588 values [channel, patch-row, patch-col], as the mmproj's patch
// embedding orders its input, padded with zeros to the GEMM's 640.
constant ushort kGlimmerPatchValues = 3 * 14 * 14;
constant ushort kGlimmerPatchDim = 640;
constant ushort kGlimmerGridSide = 32; // learned position table is 32 x 32
constant ushort kGlimmerOutput = 6656;
constant float kGlimmerRopeTheta = SPLASH_GLIMMER_VISION_ROPE_THETA;

// (row, col) of the patch at window-major token `token`.
inline uint2 glimmer_patch_position(uint token, uint grid_height, uint grid_width) {
    const uint band_tokens = uint(kGlimmerWindow) * grid_width;
    const uint band = token / band_tokens;
    const uint band_height = min(uint(kGlimmerWindow), grid_height - band * kGlimmerWindow);
    const uint in_band = token - band * band_tokens;
    const uint window = in_band / (uint(kGlimmerWindow) * band_height);
    const uint window_width = min(uint(kGlimmerWindow), grid_width - window * kGlimmerWindow);
    const uint local = in_band - window * kGlimmerWindow * band_height;
    const uint block = local / (kGlimmerMerge * kGlimmerMerge);
    const uint inner = local % (kGlimmerMerge * kGlimmerMerge);
    const uint blocks_w = window_width / kGlimmerMerge;
    return uint2(band * kGlimmerWindow + (block / blocks_w) * kGlimmerMerge + inner / kGlimmerMerge,
                 window * kGlimmerWindow + (block % blocks_w) * kGlimmerMerge + inner % kGlimmerMerge);
}

// Patchify: uint8 RGB pixels (H, W, 3), H and W 14 per patch, into half
// patch rows (patches, 640) normalized (x / 255 - 0.5) / 0.5, the columns
// past a patch's 588 values zero, so the patch embedding reads finite rows.
kernel void glimmer_vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device half *patches [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device half *row = patches + ulong(token) * kGlimmerPatchDim;
    const uint2 position = glimmer_patch_position(token, params.grid_height, params.grid_width);
    const uint image_width = params.grid_width * kGlimmerPatch;
    for (uint feature = thread_index; feature < kGlimmerPatchDim; feature += 256) {
        if (feature >= kGlimmerPatchValues) {
            row[feature] = half(0.0f);
            continue;
        }
        const uint channel = feature / (kGlimmerPatch * kGlimmerPatch);
        const uint within = feature % (kGlimmerPatch * kGlimmerPatch);
        const uint y = position.x * kGlimmerPatch + within / kGlimmerPatch;
        const uint x = position.y * kGlimmerPatch + within % kGlimmerPatch;
        const float value = float(pixels[(ulong(y) * image_width + x) * 3 + channel]);
        row[feature] = half(value * (1.0f / 127.5f) - 1.0f);
    }
}

// One axis's two bilinear taps without aligned corners (half-pixel
// centres), a tap past the table clamped to the edge row (border padding, as
// llama.cpp b13494's ggml_interpolate reads it: equal to its stage dump).
inline void glimmer_bilinear_taps(uint index, uint size, thread uint *tap, thread float *weight) {
    const float source = (float(index) + 0.5f) * float(kGlimmerGridSide) / float(size) - 0.5f;
    const float lower = floor(source);
    for (uint offset = 0; offset < 2; ++offset) {
        const float position = lower + float(offset);
        tap[offset] = uint(clamp(position, 0.0f, float(kGlimmerGridSide - 1)));
        weight[offset] = max(1.0f - fabs(source - position), 0.0f);
    }
}

// The fp32 rows the patch embedding adds to: each patch's position, the
// learned 32x32 table resampled to the grid, a patch's row over the table's
// rows and its column over its columns (ij indexing: the config's
// use_ij_pos_encoding, as llama.cpp's muse-glimmer-1.5 projector reads it;
// transformers @71c2a8c1 swaps the sides, which llama.cpp's embeddings and
// the config's flag both contradict).
// And each row's rotary tables, 48 angles per token (one per adjacent pair
// of head dims): pairs 0-23 the column at theta^(-2i / 48), pairs 24-47 the
// row at the same freqs, the axes 1-based (the mmproj's q/k layout, llama.cpp
// build_rope_2d).
kernel void glimmer_vision_prepare_positions(
    device const bfloat *table [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device float *rope_cos [[buffer(2)]],
    device float *rope_sin [[buffer(3)]],
    constant VisionGridParams &params [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device float *out = hidden + ulong(token) * kGlimmerHidden;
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

    if (thread_index < kGlimmerHeadDim / 2) {
        constexpr uint half_dim = kGlimmerHeadDim / 2;  // 48 pairs: 24 column freqs, then 24 row freqs
        constexpr uint axis_freqs = half_dim / 2;
        const uint pair = thread_index % axis_freqs;
        const uint axis = (thread_index < axis_freqs ? position.y : position.x) + 1;
        const float inverse = precise::pow(kGlimmerRopeTheta, -float(2 * pair) / float(half_dim));
        const float angle = float(axis) * inverse;
        rope_cos[ulong(token) * kGlimmerHeadDim + thread_index] = precise::cos(angle);
        rope_sin[ulong(token) * kGlimmerHeadDim + thread_index] = precise::sin(angle);
    }
}

// QKV preparation: the rotary embedding of adjacent pairs, x[2i] and
// x[2i + 1] -> (x[2i] cos - x[2i + 1] sin, x[2i + 1] cos + x[2i] sin) at
// angle i (transformers' rotate_half does not match the mmproj), on queries and
// keys, and the scatter of q, k and v (each row's [0, 1536), [1536, 3072),
// [3072, 4608), head-major) into (heads, padded_tokens, 96). Rows from
// `tokens` on are zero, so whole 128-key tiles read finite values under the
// softmax mask; a window's attention reads the next window's rows past its
// own, finite, under the same mask.
kernel void glimmer_vision_qkv_prepare(
    device const half *qkv [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    device half *queries [[buffer(3)]],
    device half *keys [[buffer(4)]],
    device half *values [[buffer(5)]],
    constant VisionQkvParams &params [[buffer(6)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const bool valid = token < params.tokens;
    device const half *row = qkv + ulong(token) * 3 * kGlimmerHidden;
    device const float *cos_row = rope_cos + ulong(token) * kGlimmerHeadDim;
    device const float *sin_row = rope_sin + ulong(token) * kGlimmerHeadDim;
    for (uint index = thread_index; index < kGlimmerHidden; index += 256) {
        const uint head = index / kGlimmerHeadDim;
        const uint dim = index % kGlimmerHeadDim;
        const ulong plane = (ulong(head) * params.padded_tokens + token) * kGlimmerHeadDim + dim;
        if (!valid) {
            queries[plane] = half(0.0f);
            keys[plane] = half(0.0f);
            values[plane] = half(0.0f);
            continue;
        }
        const bool even = (dim & 1u) == 0;
        const uint partner = even ? index + 1 : index - 1;
        const float sign = even ? -1.0f : 1.0f;
        const float cos_value = cos_row[dim / 2];
        const float sin_value = sin_row[dim / 2];
        queries[plane] = half(float(row[index]) * cos_value + sign * float(row[partner]) * sin_value);
        keys[plane] = half(float(row[kGlimmerHidden + index]) * cos_value +
                           sign * float(row[kGlimmerHidden + partner]) * sin_value);
        values[plane] = row[2 * kGlimmerHidden + index];
    }
}

// The projector's last step: its weightless RMSNorm over each 6656-wide
// merged row of halves (the text model's epsilon), written bf16 to the merged
// token's raster row of the image's embeddings. One threadgroup of 256 a row.
kernel void glimmer_vision_output(
    device const half *projected [[buffer(0)]],
    device bfloat *embeddings [[buffer(1)]],
    constant GlimmerVisionOutputParams &params [[buffer(2)]],
    uint merged [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[8];
    device const half *in = projected + ulong(merged) * kGlimmerOutput;
    float sum = 0.0f;
    for (uint dim = thread_index; dim < kGlimmerOutput; dim += 256) {
        const float value = float(in[dim]);
        sum += value * value;
    }
    sum = simd_sum(sum);
    if (simd_lane == 0)
        partial[simd_group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint group = 0; group < 8; ++group)
        total += partial[group];
    const float inverse = rsqrt(total / float(kGlimmerOutput) + params.epsilon);

    const uint2 position =
        glimmer_patch_position(merged * kGlimmerMerge * kGlimmerMerge, params.grid_height, params.grid_width);
    const uint raster = (position.x / kGlimmerMerge) * (params.grid_width / kGlimmerMerge) +
                        position.y / kGlimmerMerge;
    device bfloat *out = embeddings + ulong(raster) * kGlimmerOutput;
    for (uint dim = thread_index; dim < kGlimmerOutput; dim += 256)
        out[dim] = bfloat(float(in[dim]) * inverse);
}

static_assert(kGlimmerHeads * kGlimmerHeadDim == kGlimmerHidden, "Glimmer's heads cover its width");
