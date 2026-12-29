// Kernels of the Pixtral vision tower alone (ops/PixtralVision.cpp), 256 threads a threadgroup.
// Tokens are merge-block-major, four consecutive rows a 2 x 2 unit.

#include "metal/abi/Vision.h"
#include "metal/kernels/common/merge_blocks.h"
#include <metal_stdlib>

using namespace metal;

constant ushort kPixtralHidden = 2048;
constant ushort kPixtralHeadDim = 128;
constant ushort kPixtralPatch = 14;
// [channel, patch-row, patch-col], as the image stores the patch embedding, zero-padded to the GEMM's 640.
constant ushort kPixtralPatchValues = 3 * kPixtralPatch * kPixtralPatch;
constant ushort kPixtralPatchDim = 640;
constant ushort kPixtralPairs = kPixtralHeadDim / 2;
constant float kPixtralRopeTheta = SPLASH_PIXTRAL_VISION_ROPE_THETA;
// Of pixels in [0, 1], a channel each.
constant float3 kPixtralMean = SPLASH_PIXTRAL_VISION_MEAN;
constant float3 kPixtralDeviation = SPLASH_PIXTRAL_VISION_DEVIATION;

// uint8 RGB (H, W, 3) into normalized bf16 patch rows. Zeroes the residual rows the patch embedding adds to.
kernel void pixtral_vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device bfloat *patches [[buffer(1)]],
    device float *hidden [[buffer(2)]],
    constant VisionGridParams &params [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const uint2 position = merge_block_position(token, params.grid_width);
    const uint image_width = params.grid_width * kPixtralPatch;
    device bfloat *row = patches + ulong(token) * kPixtralPatchDim;
    for (uint feature = thread_index; feature < kPixtralPatchDim; feature += 256) {
        if (feature >= kPixtralPatchValues) {
            row[feature] = bfloat(0.0f);
            continue;
        }
        const uint channel = feature / (kPixtralPatch * kPixtralPatch);
        const uint within = feature % (kPixtralPatch * kPixtralPatch);
        const uint y = position.x * kPixtralPatch + within / kPixtralPatch;
        const uint x = position.y * kPixtralPatch + within % kPixtralPatch;
        const float value = float(pixels[(ulong(y) * image_width + x) * 3 + channel]) * (1.0f / 255.0f);
        row[feature] = bfloat((value - kPixtralMean[channel]) / kPixtralDeviation[channel]);
    }
    for (uint column = thread_index; column < kPixtralHidden; column += 256)
        hidden[ulong(token) * kPixtralHidden + column] = 0.0f;
}

// [position][pair] (cos, sin) of the position times theta^(-2 pair / 128), for rows and columns alike.
kernel void pixtral_vision_rope_table(
    device float2 *table [[buffer(0)]],
    uint position [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    if (thread_index >= kPixtralPairs) return;
    const float angle = float(position) *
        precise::pow(kPixtralRopeTheta, -float(2 * thread_index) / float(kPixtralHeadDim));
    table[position * kPixtralPairs + thread_index] = float2(precise::cos(angle), precise::sin(angle));
}

// Rotates the adjacent pairs of q and k in place, the first 4096 values of a token's q|k|v row: a head's first 32
// pairs turn by the patch's row at the table's even frequencies, its last 32 by the column at the odd ones.
kernel void pixtral_vision_rope(
    device bfloat *qkv [[buffer(0)]],
    device const float2 *table [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    constexpr uint half_pairs = kPixtralPairs / 2;
    const uint2 position = merge_block_position(token, params.grid_width);
    device bfloat2 *row = reinterpret_cast<device bfloat2 *>(qkv + ulong(token) * 3 * kPixtralHidden);
    for (uint index = thread_index; index < kPixtralHidden; index += 256) {
        const uint pair = index % kPixtralPairs;
        const bool column = pair >= half_pairs;
        const float2 turn = table[position[column] * kPixtralPairs + 2 * (pair % half_pairs) + column];
        const float2 x = float2(row[index]);
        row[index] = bfloat2(float2(x.x * turn.x - x.y * turn.y, x.y * turn.x + x.x * turn.y));
    }
}

// Merged token m's four rows s side by side for each channel: value c * 4 + s is channel c of row s.
kernel void pixtral_vision_merge(
    device const bfloat *normalized [[buffer(0)]],
    device bfloat4 *merged [[buffer(1)]],
    uint unit [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device const bfloat *in = normalized + ulong(unit) * 4 * kPixtralHidden;
    for (uint channel = thread_index; channel < kPixtralHidden; channel += 256)
        merged[ulong(unit) * kPixtralHidden + channel] =
            bfloat4(in[channel], in[kPixtralHidden + channel], in[2 * kPixtralHidden + channel],
                    in[3 * kPixtralHidden + channel]);
}

static_assert(kPixtralPatchValues <= kPixtralPatchDim && kPixtralPatchDim % 128 == 0,
              "a patch row is whole 128-wide chunks");
