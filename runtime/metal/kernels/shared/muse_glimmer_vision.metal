// Muse Glimmer 1.5's vision tower's own kernels (ops/MuseGlimmerVision.cpp):
// pixel patchify, the position rows with the rotary tables, the rotation of
// the queries and keys in place, and the merger's input rows. Its
// projections, LayerNorms and attention are the shared dense operators
// (shared/dense_linear.metal, shared/gguf_linear.metal's dense tile,
// shared/normalization.metal, shared/dense_attention.metal), as the other
// towers' are. 256 threads a threadgroup, one token or merged token each.
//
// Token order: the reference's window order. The grid is cut into windows
// of kMuseGridSide patches a side from its top left (those at its bottom
// and right edges cut there); the windows follow each other row-major, and
// a window's patches are row-major inside it. A window is then one run of
// rows, which a window block's attention takes alone, and the residual
// stream keeps this order from the patchify to the merge, which reads it
// back in the merged grid's raster order.

#include "metal/abi/Vision.h"
#include <metal_stdlib>

using namespace metal;

constant ushort kMuseHidden = 1536;
constant ushort kMuseHeadDim = 96;
constant ushort kMusePatch = 14;
constant ushort kMuseMerge = 2;
// A patch's values [channel, frame, patch-row, patch-col] over its two
// temporal frames, as the image stores its patch embedding's input
// (model/MuseGlimmerVision.hpp), padded with zeros to the GEMM's 1280.
constant ushort kMuseFrames = 2;
constant ushort kMusePatchValues = 3 * kMuseFrames * kMusePatch * kMusePatch;
constant ushort kMusePatchDim = 1280;
// The learned position table's side, which is a window's too.
constant uint kMuseGridSide = 32;
constant float kMuseRopeTheta = SPLASH_MUSE_GLIMMER_VISION_ROPE_THETA;

// (row, col) of token `token` in window order.
inline uint2 muse_glimmer_patch_position(uint token, uint grid_height, uint grid_width) {
    const uint band = token / (kMuseGridSide * grid_width);
    const uint band_height = min(kMuseGridSide, grid_height - band * kMuseGridSide);
    const uint in_band = token - band * kMuseGridSide * grid_width;
    // The windows before this one in its band are whole ones.
    const uint window = in_band / (kMuseGridSide * band_height);
    const uint window_width = min(kMuseGridSide, grid_width - window * kMuseGridSide);
    const uint in_window = in_band - window * kMuseGridSide * band_height;
    return uint2(band * kMuseGridSide + in_window / window_width,
                 window * kMuseGridSide + in_window % window_width);
}

// The token of the patch at (row, col), in window order.
inline uint muse_glimmer_patch_token(uint row, uint col, uint grid_height, uint grid_width) {
    const uint band = row / kMuseGridSide, window = col / kMuseGridSide;
    const uint band_height = min(kMuseGridSide, grid_height - band * kMuseGridSide);
    const uint window_width = min(kMuseGridSide, grid_width - window * kMuseGridSide);
    return band * kMuseGridSide * grid_width + window * kMuseGridSide * band_height +
           (row % kMuseGridSide) * window_width + col % kMuseGridSide;
}

// Patchify: uint8 RGB pixels (H, W, 3) of each frame, back to back, 14 per
// patch, into bf16 patch rows (tokens, 1280) in window order, normalized x /
// 127.5 - 1, a patch's values [channel, frame, patch-row, patch-col]: an
// image's one frame in both temporal frames, as the reference's processor
// fills them, or a video group's two, its first frame in the first, and the
// columns past the 1176 zero.
kernel void muse_glimmer_vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device bfloat *patches [[buffer(1)]],
    constant MuseGlimmerGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const uint2 position = muse_glimmer_patch_position(token, params.grid_height, params.grid_width);
    const uint image_width = params.grid_width * kMusePatch;
    // A frame's bytes; an image's one frame stands in both slots.
    const ulong frame_bytes = params.frames > 1 ? ulong(params.grid_height) * kMusePatch * image_width * 3 : 0;
    device bfloat *row = patches + ulong(token) * kMusePatchDim;
    for (uint feature = thread_index; feature < kMusePatchDim; feature += 256) {
        if (feature >= kMusePatchValues) {
            row[feature] = bfloat(0.0f);
            continue;
        }
        const uint channel = feature / (kMuseFrames * kMusePatch * kMusePatch);
        const uint frame = feature / (kMusePatch * kMusePatch) % kMuseFrames;
        const uint within = feature % (kMusePatch * kMusePatch);
        const uint y = position.x * kMusePatch + within / kMusePatch;
        const uint x = position.y * kMusePatch + within % kMusePatch;
        const ulong pixel = frame * frame_bytes + (ulong(y) * image_width + x) * 3 + channel;
        row[feature] = bfloat(float(pixels[pixel]) * (1.0f / 127.5f) - 1.0f);
    }
}

// The fp32 rows the patch embedding adds to: each patch's position, the
// learned 32x32 table resampled to the grid as grid_sample does without
// aligned corners, a patch's row over the table's rows and its column over
// its columns (half-pixel centres; a tap past the table's edge weighs
// nothing: zero padding). And each token's rotary tables, 96 cos and sin: a
// head's first 48 values rotate in adjacent pairs by the column, the last 48
// by the row, pair i at the frequency theta^(-2i / 48), the position counted
// from 1 (rows its q and k projections store pairwise, model/MuseGlimmerVision.hpp).

inline void muse_glimmer_bilinear_taps(uint index, uint size, thread uint *tap, thread float *weight) {
    const float source = (float(index) + 0.5f) * (float(kMuseGridSide) / float(size)) - 0.5f;
    const float lower = floor(source);
    for (uint offset = 0; offset < 2; ++offset) {
        const float position = lower + float(offset);
        const bool inside = position >= 0.0f && position <= float(kMuseGridSide - 1);
        tap[offset] = uint(clamp(position, 0.0f, float(kMuseGridSide - 1)));
        weight[offset] = inside ? 1.0f - fabs(source - position) : 0.0f;
    }
}

kernel void muse_glimmer_vision_prepare_positions(
    device const bfloat *table [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device float *rope_cos [[buffer(2)]],
    device float *rope_sin [[buffer(3)]],
    constant VisionGridParams &params [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const uint2 position = muse_glimmer_patch_position(token, params.grid_height, params.grid_width);
    uint row_taps[2], col_taps[2];
    float row_weights[2], col_weights[2];
    muse_glimmer_bilinear_taps(position.x, params.grid_height, row_taps, row_weights);
    muse_glimmer_bilinear_taps(position.y, params.grid_width, col_taps, col_weights);
    device float *out = hidden + ulong(token) * kMuseHidden;
    for (uint dim = thread_index; dim < kMuseHidden; dim += 256) {
        float blended = 0.0f;
        for (uint h = 0; h < 2; ++h)
            for (uint w = 0; w < 2; ++w)
                blended += row_weights[h] * col_weights[w] *
                           float(table[(ulong(row_taps[h]) * kMuseGridSide + col_taps[w]) * kMuseHidden + dim]);
        out[dim] = blended;
    }

    if (thread_index < kMuseHeadDim) {
        constexpr uint half_dim = kMuseHeadDim / 2;
        const uint pair = (thread_index % half_dim) / 2;
        const uint axis = (thread_index < half_dim ? position.y : position.x) + 1;
        const float inverse = precise::pow(kMuseRopeTheta, -float(2 * pair) / float(half_dim));
        const float angle = float(axis) * inverse;
        rope_cos[ulong(token) * kMuseHeadDim + thread_index] = precise::cos(angle);
        rope_sin[ulong(token) * kMuseHeadDim + thread_index] = precise::sin(angle);
    }
}

// The rotation of a token's queries and keys in place, its q|k row of 3072
// (q's 16 heads of 96, then k's): each adjacent pair (x0, x1) -> (x0 cos -
// x1 sin, x1 cos + x0 sin) at its pair's angle, a pair a thread, in fp32.
kernel void muse_glimmer_vision_rope(
    device bfloat *qk [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device bfloat *row = qk + ulong(token) * 2 * kMuseHidden;
    device const float *cos_row = rope_cos + ulong(token) * kMuseHeadDim;
    device const float *sin_row = rope_sin + ulong(token) * kMuseHeadDim;
    for (uint pair = thread_index; pair < kMuseHidden; pair += 256) {
        const uint index = 2 * pair, dim = index % kMuseHeadDim;
        const float cos_value = cos_row[dim], sin_value = sin_row[dim];
        const float x0 = float(row[index]), x1 = float(row[index + 1]);
        row[index] = bfloat(x0 * cos_value - x1 * sin_value);
        row[index + 1] = bfloat(x1 * cos_value + x0 * sin_value);
    }
}

// The merger's input: merged token m, raster over the (H / 2p, W / 2p) grid
// of a pool of p (1 for an image), gathers its 2x2 cells s = 0..3
// (row-major), each the fp32 mean of its p x p patches' post-LayerNorm rows
// (in window order) rounded to bf16, an image's its one patch's,
// channel-major: value c * 4 + s is channel c of cell s, as the reference
// pools a video group's raster grid and its pixel shuffle views the cells.
kernel void muse_glimmer_vision_merge(
    device const bfloat *normalized [[buffer(0)]],
    device bfloat *merged [[buffer(1)]],
    constant MuseGlimmerGridParams &params [[buffer(2)]],
    uint unit [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const uint pool = params.pool;
    const uint units_wide = params.grid_width / (kMuseMerge * pool);
    const uint top = unit / units_wide * kMuseMerge, left = unit % units_wide * kMuseMerge;
    const float scale = 1.0f / float(pool * pool);
    device bfloat *out = merged + ulong(unit) * kMuseMerge * kMuseMerge * kMuseHidden;
    for (uint s = 0; s < kMuseMerge * kMuseMerge; ++s) {
        const uint cell_row = (top + s / kMuseMerge) * pool, cell_col = (left + s % kMuseMerge) * pool;
        for (uint channel = thread_index; channel < kMuseHidden; channel += 256) {
            float sum = 0.0f;
            for (uint dy = 0; dy < pool; ++dy)
                for (uint dx = 0; dx < pool; ++dx) {
                    const uint token = muse_glimmer_patch_token(cell_row + dy, cell_col + dx, params.grid_height,
                                                                params.grid_width);
                    sum += float(normalized[ulong(token) * kMuseHidden + channel]);
                }
            out[channel * kMuseMerge * kMuseMerge + s] = bfloat(sum * scale);
        }
    }
}

static_assert(kMusePatchValues <= kMusePatchDim && kMusePatchDim % 128 == 0,
              "a patch row is whole 128-wide chunks");
