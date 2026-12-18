// Gemma 4's vision tower's own kernels (ops/Gemma4Vision.cpp), after mlx-vlm's
// models/gemma4/vision.py: pixel patchify, the position rows of its two
// learned tables (one per axis) with its 2D RoPE tables, the RMS norms of its
// sandwich blocks, the per-head q/k/v norms and RoPE into the dense
// attention's planes, the gated MLP's product, and the 3x3 pooling with its
// standardization and the projector's input norm. Its projections and
// attention are the shared dense operators (shared/dense_linear.metal,
// shared/dense_attention.metal). 256 threads (8 simdgroups) a threadgroup.
//
// Token order: pooling-window-major, each run of nine patches one 3x3 window
// of one soft token, the windows row-major over the pooled grid. Attention
// does not depend on the order (every row carries its own position), and the
// pooling reads each token's patches as one run.

#include "metal/abi/DenseAttention.h"
#include "metal/abi/Vision.h"
#include <metal_stdlib>

using namespace metal;

constant ushort kGemmaHeads = 16;
constant ushort kGemmaHeadDim = 72;
// Q/K are stored padded as the dense attention reads them (80 dimensions).
constant ushort kGemmaQkDim = splash_dense_attention_padded(kGemmaHeadDim);
// A head's RoPE part per axis: its first 36 dimensions rotate by the column,
// the next 36 by the row, each part's halves of 18 together.
constant ushort kGemmaRopePart = kGemmaHeadDim / 2;
constant ushort kGemmaHidden = 1152;
constant ushort kGemmaPatch = 16;
constant ushort kGemmaPool = SPLASH_GEMMA4_VISION_POOL;
constant ushort kGemmaPatchDim = 3 * 16 * 16;
constant uint kGemmaTableRows = SPLASH_GEMMA4_VISION_TABLE_ROWS;
constant float kGemmaRopeTheta = SPLASH_GEMMA4_VISION_ROPE_THETA;
constant float kGemmaEpsilon = SPLASH_GEMMA4_VISION_NORM_EPSILON;

// (row, col) of patch `token` in pooling-window-major order.
inline uint2 gemma4_patch_position(uint token, uint grid_width) {
    uint windows_w = grid_width / kGemmaPool;
    uint window = token / (kGemmaPool * kGemmaPool);
    uint inner = token % (kGemmaPool * kGemmaPool);
    return uint2((window / windows_w) * kGemmaPool + inner / kGemmaPool,
                 (window % windows_w) * kGemmaPool + inner % kGemmaPool);
}

// The sum of a threadgroup's 256 values, every thread's.
inline float gemma4_threadgroup_sum(float value, threadgroup float *partials, uint thread_index) {
    value = simd_sum(value);
    if (thread_index % 32 == 0) partials[thread_index / 32] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < 8; ++s) total += partials[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Patchify: uint8 RGB pixels (H, W, 3) into bf16 patch rows (patches, 768),
// each patch's values [patch-row, patch-col, channel] as the patch embedding
// (mlx-vlm's _patchify) reads them, rescaled as its processor does (x * 1/255
// in fp32) and normalized 2 (x - 0.5).
kernel void gemma4_vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device bfloat *patches [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    uint2 position = gemma4_patch_position(token, params.grid_width);
    uint image_width = params.grid_width * kGemmaPatch;
    device bfloat *row = patches + ulong(token) * kGemmaPatchDim;
    for (uint feature = thread_index; feature < kGemmaPatchDim; feature += 256) {
        uint patch_row = feature / (3 * kGemmaPatch);
        uint patch_col = feature / 3 % kGemmaPatch;
        uint channel = feature % 3;
        ulong pixel = (ulong(position.x * kGemmaPatch + patch_row) * image_width +
                       position.y * kGemmaPatch + patch_col) * 3 + channel;
        float value = float(pixels[pixel]) * (1.0f / 255.0f);
        row[feature] = bfloat(2.0f * (value - 0.5f));
    }
}

// The fp32 residual rows the patch embedding adds to: the column's row of the
// first table plus the row's row of the second (position_embedding_table
// [2][10240][1152]); and the RoPE tables, 72 values a token: the column's
// angles at theta^(-2i / 36) for i < 18, twice, then the row's.
kernel void gemma4_vision_prepare_positions(
    device const bfloat *table [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device float *rope_cos [[buffer(2)]],
    device float *rope_sin [[buffer(3)]],
    constant VisionGridParams &params [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    uint2 position = gemma4_patch_position(token, params.grid_width);
    device const bfloat *column = table + ulong(position.y) * kGemmaHidden;
    device const bfloat *row = table + (ulong(kGemmaTableRows) + position.x) * kGemmaHidden;
    device float *out = hidden + ulong(token) * kGemmaHidden;
    for (uint dim = thread_index; dim < kGemmaHidden; dim += 256)
        out[dim] = float(column[dim]) + float(row[dim]);
    if (thread_index < kGemmaHeadDim) {
        uint part = thread_index / kGemmaRopePart;
        uint frequency = thread_index % kGemmaRopePart % (kGemmaRopePart / 2);
        float timescale = pow(kGemmaRopeTheta, 2.0f * float(frequency) / float(kGemmaRopePart));
        float angle = float(part ? position.x : position.y) / timescale;
        rope_cos[ulong(token) * kGemmaHeadDim + thread_index] = cos(angle);
        rope_sin[ulong(token) * kGemmaHeadDim + thread_index] = sin(angle);
    }
}

// An RMS norm with its weight of one fp32 residual row into bf16 (a block's
// input and pre-feed-forward norms): x / sqrt(mean(x^2) + epsilon) * weight.
kernel void gemma4_vision_rms_norm(
    device const float *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    threadgroup float partials[8];
    device const float *x = input + ulong(row) * kGemmaHidden;
    float squares = 0.0f;
    for (uint dim = thread_index; dim < kGemmaHidden; dim += 256) squares += x[dim] * x[dim];
    float scale = rsqrt(gemma4_threadgroup_sum(squares, partials, thread_index) / kGemmaHidden + kGemmaEpsilon);
    for (uint dim = thread_index; dim < kGemmaHidden; dim += 256)
        output[ulong(row) * kGemmaHidden + dim] = bfloat(x[dim] * scale * float(weight[dim]));
}

// The sandwich's post norm and residual add: hidden += rms(x) * weight, x a
// bf16 row of the attention's output projection or the MLP's down.
kernel void gemma4_vision_norm_add(
    device const bfloat *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device float *hidden [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    threadgroup float partials[8];
    device const bfloat *x = input + ulong(row) * kGemmaHidden;
    float squares = 0.0f;
    for (uint dim = thread_index; dim < kGemmaHidden; dim += 256) squares += float(x[dim]) * float(x[dim]);
    float scale = rsqrt(gemma4_threadgroup_sum(squares, partials, thread_index) / kGemmaHidden + kGemmaEpsilon);
    device float *out = hidden + ulong(row) * kGemmaHidden;
    for (uint dim = thread_index; dim < kGemmaHidden; dim += 256)
        out[dim] += float(x[dim]) * scale * float(weight[dim]);
}

// The q/k/v rows (tokens, 3 x 1152) into the dense attention's planes, a
// simdgroup a head at a time: q and k RMS-normed over their head with their
// norms' weights, then each RoPE part rotated (rotate_half within the part,
// at the token's column and row), v RMS-normed without a weight. Q, K:
// (heads, padded_tokens, 80); V: (heads, padded_tokens, 72). Padded tokens
// are written as zeros so whole 128-key tiles read finite values.
kernel void gemma4_vision_qkv_prepare(
    device const bfloat *qkv [[buffer(0)]],
    device const bfloat *query_norm [[buffer(1)]],
    device const bfloat *key_norm [[buffer(2)]],
    device const float *rope_cos [[buffer(3)]],
    device const float *rope_sin [[buffer(4)]],
    device bfloat *queries [[buffer(5)]],
    device bfloat *keys [[buffer(6)]],
    device bfloat *values [[buffer(7)]],
    constant VisionQkvParams &params [[buffer(8)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    threadgroup float normed[8][kGemmaHeadDim];
    const uint simdgroup = thread_index / 32, lane = thread_index % 32;
    const bool valid = token < params.tokens;
    device const bfloat *row = qkv + ulong(token) * 3 * kGemmaHidden;
    device const float *cos_row = rope_cos + ulong(token) * kGemmaHeadDim;
    device const float *sin_row = rope_sin + ulong(token) * kGemmaHeadDim;
    for (uint head = simdgroup; head < kGemmaHeads; head += 8) {
        ulong plane = ulong(head) * params.padded_tokens + token;
        for (uint kind = 0; kind < 3; ++kind) {
            if (!valid) {
                for (uint dim = lane; dim < kGemmaQkDim; dim += 32) {
                    if (kind < 2) (kind ? keys : queries)[plane * kGemmaQkDim + dim] = bfloat(0.0f);
                    else if (dim < kGemmaHeadDim) values[plane * kGemmaHeadDim + dim] = bfloat(0.0f);
                }
                continue;
            }
            device const bfloat *x = row + kind * kGemmaHidden + head * kGemmaHeadDim;
            float squares = 0.0f;
            for (uint dim = lane; dim < kGemmaHeadDim; dim += 32) squares += float(x[dim]) * float(x[dim]);
            float scale = rsqrt(simd_sum(squares) / kGemmaHeadDim + kGemmaEpsilon);
            if (kind == 2) {
                for (uint dim = lane; dim < kGemmaHeadDim; dim += 32)
                    values[plane * kGemmaHeadDim + dim] = bfloat(float(x[dim]) * scale);
                continue;
            }
            device const bfloat *norm = kind ? key_norm : query_norm;
            for (uint dim = lane; dim < kGemmaHeadDim; dim += 32)
                normed[simdgroup][dim] = float(x[dim]) * scale * float(norm[dim]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device bfloat *out = (kind ? keys : queries) + plane * kGemmaQkDim;
            for (uint dim = lane; dim < kGemmaQkDim; dim += 32) {
                if (dim >= kGemmaHeadDim) {
                    out[dim] = bfloat(0.0f);
                    continue;
                }
                uint within = dim % kGemmaRopePart, base = dim - within;
                uint half_part = kGemmaRopePart / 2;
                uint partner = base + (within < half_part ? within + half_part : within - half_part);
                float sign = within < half_part ? -1.0f : 1.0f;
                out[dim] = bfloat(normed[simdgroup][dim] * cos_row[dim] +
                                  sign * normed[simdgroup][partner] * sin_row[dim]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// The gated MLP's product of a row: gate (its projection's GELU-tanh
// epilogue applied) times up, in place over gate. Its padded columns are
// zero in both.
kernel void gemma4_vision_gate_multiply(
    device bfloat *gate [[buffer(0)]],
    device const bfloat *up [[buffer(1)]],
    constant uint &width [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    ulong start = ulong(row) * width;
    for (uint column = thread_index; column < width; column += 256)
        gate[start + column] = bfloat(float(gate[start + column]) * float(up[start + column]));
}

// The pooling of one soft token: the mean of its window's nine patch rows
// times sqrt(1152), standardized (x - std_bias) * std_scale, then the
// projector's RMS norm without a weight, into its bf16 row.
kernel void gemma4_vision_pool(
    device const float *hidden [[buffer(0)]],
    device const bfloat *standard_bias [[buffer(1)]],
    device const bfloat *standard_scale [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    threadgroup float partials[8];
    threadgroup float pooled[kGemmaHidden];
    constexpr uint window = kGemmaPool * kGemmaPool;
    const float root = sqrt(float(kGemmaHidden));
    device const float *rows = hidden + ulong(token) * window * kGemmaHidden;
    float squares = 0.0f;
    for (uint dim = thread_index; dim < kGemmaHidden; dim += 256) {
        float sum = 0.0f;
        for (uint patch = 0; patch < window; ++patch) sum += rows[patch * kGemmaHidden + dim];
        float value = (sum / float(window) * root - float(standard_bias[dim])) * float(standard_scale[dim]);
        pooled[dim] = value;
        squares += value * value;
    }
    float scale = rsqrt(gemma4_threadgroup_sum(squares, partials, thread_index) / kGemmaHidden + kGemmaEpsilon);
    for (uint dim = thread_index; dim < kGemmaHidden; dim += 256)
        output[ulong(token) * kGemmaHidden + dim] = bfloat(pooled[dim] * scale);
}
