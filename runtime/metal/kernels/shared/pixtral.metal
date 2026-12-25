#include "metal/abi/Vision.h"
using namespace metal;

// Flatten one RGB patch in convolution order (channel, y, x).
kernel void pixtral_patches(device const uchar *pixels [[buffer(0)]], device bfloat *patches [[buffer(1)]],
                            constant VisionGridParams &grid [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  constexpr float mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float deviation[] = {0.26862954f, 0.26130258f, 0.27577711f};
  const uint patch = i / 588, channel = i / 196 % 3;
  const uint y = (patch / grid.grid_width) * 14 + i / 14 % 14;
  const uint x = (patch % grid.grid_width) * 14 + i % 14;
  const float value = float(pixels[(y * grid.grid_width * 14 + x) * 3 + channel]) / 255.0f;
  patches[i] = bfloat((value - mean[channel]) / deviation[channel]);
}

kernel void pixtral_norm(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                         device bfloat *out [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float sum = 0;
  for (uint c = tid; c < 2048; c += 256) {
    const float v = float(x[row * 2048 + c]);
    sum += v * v;
  }
  const float local = simd_sum(sum);
  if (!lane) partial[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  for (uint j = 0; j < 8; ++j) sum += partial[j];
  const float scale = rsqrt(sum / 2048.0f + 1e-5f);
  for (uint c = tid; c < 2048; c += 256) {
    const uint i = row * 2048 + c;
    out[i] = bfloat(float(x[i]) * scale * float(weight[c]));
  }
}

inline bfloat2 pixtral_rotate(bfloat2 x, float cosine, float sine) {
  return bfloat2(float2(float(x.x) * cosine - float(x.y) * sine, float(x.y) * cosine + float(x.x) * sine));
}

// The two axes take alternating frequencies, rows in the first half of a head.
kernel void pixtral_rope(device bfloat2 *q [[buffer(0)]], device bfloat2 *k [[buffer(1)]],
                         constant VisionGridParams &grid [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const uint token = i / 1024, pair = i % 64;
  const uint pos = pair < 32 ? token / grid.grid_width : token % grid.grid_width;
  const float angle = pos * pow(10000.0f, -float(2 * (pair % 32) + pair / 32) / 64.0f);
  const float cosine = cos(angle), sine = sin(angle);
  q[i] = pixtral_rotate(q[i], cosine, sine);
  k[i] = pixtral_rotate(k[i], cosine, sine);
}

kernel void pixtral_swiglu(device bfloat *gate [[buffer(0)]], device const bfloat *up [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
  const float x = float(gate[i]);
  gate[i] = bfloat(float(up[i]) * x / (1.0f + exp(-x)));
}

// Four adjacent patches per channel, then the next channel.
kernel void pixtral_merge(device const bfloat *x [[buffer(0)]], device bfloat *out [[buffer(1)]],
                          constant VisionGridParams &grid [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const uint patch = i / 2048;
  const uint y = patch / grid.grid_width, x0 = patch % grid.grid_width;
  const uint token = (y / 2) * (grid.grid_width / 2) + x0 / 2;
  out[token * 8192 + (i % 2048) * 4 + (y % 2) * 2 + x0 % 2] = x[i];
}

kernel void pixtral_inject(device const bfloat *rows [[buffer(0)]], device float *streams [[buffer(1)]],
                           constant uint &start [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  for (uint j = 0; j < 3; ++j)
    streams[((start + i / 3072) * 3 + j) * 3072 + i % 3072] = float(rows[i]);
}
