// What the attention of an image's places over one another (diffusion/
// ImageAttention.hpp) needs beside the matrix products of projection.metal.
#include "metal/abi/Diffusion.h"
#include "metal/kernels/diffusion/load_four.h"
#include <metal_stdlib>

using namespace metal;

// rows[place] = the channels of an fp32 image normalized in groups, in bf16.
// Grid {channels / 128, places / 8}, a simdgroup a place, a lane four channels.
kernel void diffusion_image_rows(device const float *image [[buffer(0)]],
                                 device const float2 *statistics [[buffer(1)]],
                                 device const float *scale [[buffer(2)]],
                                 device const float *shift [[buffer(3)]],
                                 device bfloat *rows [[buffer(4)]],
                                 constant DiffusionImageParams &p [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  const uint channel = (group.x * 32 + lane) * 4, place = group.y * DIFFUSION_IMAGE_POINT_COLUMNS + simdgroup;
  if (place >= p.height * p.width) return;
  const float2 normal = statistics[channel / (p.channels / DIFFUSION_IMAGE_GROUPS)];
  const ulong at = ulong(place) * p.channels + channel;
  store4(rows + at, (load4(image + at) - normal.x) * normal.y * load4(scale + channel) + load4(shift + channel));
}

// shares[row] = softmax(scores[row] scale) over the image's places, from fp32 to
// bf16, 0 for the scores past them, which fill up a tile. A threadgroup computes
// one row, a lane four scores of each 128 its simdgroup takes. Grid {rows}.
kernel void diffusion_shares(device const float *scores [[buffer(0)]],
                             device bfloat *shares [[buffer(1)]],
                             constant DiffusionSharesParams &p [[buffer(2)]],
                             uint row [[threadgroup_position_in_grid]],
                             ushort simdgroup [[simdgroup_index_in_threadgroup]],
                             ushort simdgroups [[simdgroups_per_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float maxima[32], totals[32];
  scores += ulong(row) * p.stride;
  shares += ulong(row) * p.stride;
  const uint first = (simdgroup * 32 + lane) * 4, step = simdgroups * 128;
  const auto score = [&](uint place) {
    return select(load4(scores + place), float4(-INFINITY), place + uint4(0, 1, 2, 3) >= p.places);
  };
  // Of the greatest one's share. Only the difference is scaled: a scaled score,
  // which can reach 4e7, rounds by whole units, and not the same way in each use.
  const auto part = [&](uint place, float greatest) { return exp((score(place) - greatest) * p.scale); };
  float4 most = -INFINITY;
  for (uint place = first; place < p.places; place += step) most = max(most, score(place));
  float greatest = simd_max(max(max(most.x, most.y), max(most.z, most.w)));
  if (lane == 0) maxima[simdgroup] = greatest;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (ushort s = 0; s < simdgroups; ++s) greatest = max(greatest, maxima[s]);
  float4 sums = 0.0f;
  for (uint place = first; place < p.places; place += step) sums += part(place, greatest);
  float sum = simd_sum(dot(sums, 1.0f));
  if (lane == 0) totals[simdgroup] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0.0f;
  for (ushort s = 0; s < simdgroups; ++s) sum += totals[s];
  for (uint place = first; place < p.stride; place += step)
    store4(shares + place, place < p.places ? part(place, greatest) / sum : 0.0f);
}
