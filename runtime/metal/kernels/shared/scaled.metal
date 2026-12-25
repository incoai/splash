#include "metal/kernels/common/sgmatrix.h"
#include "metal/abi/Scaled.h"
#include "metal/kernels/common/activation.h"
#include <metal_stdlib>
using namespace metal;

// Three radix-eight passes in descending stride order. A thread always owns
// all eight entries it replaces, so only the change of stride needs a barrier.
inline void scaled_transform(thread float *a, threadgroup float *block, uint tid) {
  for (uint stride = 64; stride; stride >>= 3) {
    uint first = tid / stride * (8 * stride) + tid % stride;
    if (stride != 64)
      for (uint j = 0; j < 8; ++j) a[j] = block[first + stride * j];
    for (uint step = 4; step; step >>= 1) {
      for (uint j = 0; j < 8; ++j) {
        if (j & step) continue;
        float x = a[j], y = a[j | step];
        a[j] = x + y;
        a[j | step] = x - y;
      }
    }
    if (stride != 1) {
      for (uint j = 0; j < 8; ++j) block[first + stride * j] = a[j];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

constant constexpr float kScaledNorm = 0.04419417382415922f; // 1 / sqrt(512)

kernel void scaled_rotate(device const bfloat *x [[buffer(0)]], device const half *d [[buffer(1)]],
                          device half *z [[buffer(2)]], constant ScaledParams &p [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float block[512];
  const uint col = group.x * 512;
  const ulong base = ulong(group.y) * p.inputs + col;
  float a[8];
  for (uint j = 0; j < 8; ++j) {
    uint i = tid + j * 64;
    a[j] = float(x[base + i]) * float(d[col + i]);
  }
  scaled_transform(a, block, tid);
  for (uint j = 0; j < 8; ++j) {
    // The two halfwords of 8 signed codes each decode as interleaved pairs.
    uint i = p.bits == 2 ? (tid / 2) * 16 + 2 * j + (tid & 1) : tid * 8 + j;
    // The matrix tile consumes X transposed, two adjacent prompt rows per lane.
    ulong at = p.rows ? ulong(col + i) * p.rows + group.y : base + i;
    z[at] = half(a[j] * kScaledNorm);
  }
}

inline void scaled_write(device uchar *out, ulong i, float x, bool fp32) {
  if (fp32) reinterpret_cast<device float *>(out)[i] = x;
  else reinterpret_cast<device bfloat *>(out)[i] = bfloat(x);
}

kernel void scaled_embed(device const uint *tokens [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                         device const half *d [[buffer(2)]], device const half *scales [[buffer(3)]],
                         device uchar *out [[buffer(4)]], constant ScaledParams &p [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float block[512];
  uint token = tokens[group.y] < p.outputs ? tokens[group.y] : 0;
  uint col = group.x * 512;
  float a[8];
  for (uint j = 0; j < 8; ++j) {
    ulong i = ulong(token) * p.inputs + col + tid + j * 64;
    ulong b = i / 8 * 3;
    uint bits = uint(codes[b]) | (uint(codes[b + 1]) << 8) | (uint(codes[b + 2]) << 16);
    a[j] = (float((bits >> (3 * (tid % 8))) & 7) - 3.5f) * float(scales[i / 64]);
  }
  scaled_transform(a, block, tid);
  for (uint j = 0; j < 8; ++j) {
    uint i = col + tid * 8 + j;
    scaled_write(out, ulong(group.y) * p.inputs + i, a[j] * kScaledNorm * float(d[i]), p.fp32);
  }
}

// One simdgroup reduces a single output, keeping the reduction order
// independent of the batch size. Neither path materializes dense weights.
kernel void scaled_product(device const half *z [[buffer(0)]], device const uint *codes [[buffer(1)]],
                           device const half *factors [[buffer(2)]], device const half *scales [[buffer(3)]],
                           device const bfloat *gate [[buffer(4)]], device uchar *out [[buffer(5)]],
                           constant ScaledParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  device const half *x = z + ulong(group.y) * p.inputs;
  float sum = 0;
  if (p.bits == 2) {
    constexpr half lut[4] = {0.62h, 0.86h, 1.12h, 1.48h};
    device const half *rows = factors + p.inputs;
    device const uchar *gains = reinterpret_cast<device const uchar *>(rows + p.outputs);
    for (uint b = lane; b < p.inputs / 16; b += 32) {
      ulong i = ulong(group.x) * (p.inputs / 16) + b;
      uint word = codes[i];
      half4 w[4];
      for (uint j = 0; j < 4; ++j) {
        uint2 pair = uint2(word << (4 * j), word << (4 * j + 2));
        w[j] = as_type<half4>(pair & 0xc000c000u);
      }
      device const half4 *v = reinterpret_cast<device const half4 *>(x + b * 16);
      half subtotal = dot(w[0], v[0]) + dot(w[1], v[1]) + dot(w[2], v[2]) + dot(w[3], v[3]);
      half scale = lut[(gains[i / 4] >> (2 * (b % 4))) & 3] * scales[i / 8];
      sum += float(subtotal * scale);
    }
    // Signed two-bit fields in the high bits of a half represent 0, +2 or -2.
    sum = simd_sum(sum) * float(rows[group.x]) * 0.5f;
  } else if (p.bits == 8) {
    device const char *values = reinterpret_cast<device const char *>(codes);
    for (uint j = lane; j < p.inputs; j += 32) {
      ulong i = ulong(group.x) * p.inputs + j;
      sum += float(half(values[i]) * scales[i / 64]) * float(x[j]);
    }
    sum = simd_sum(sum);
  } else {
    for (uint b = lane; b < p.inputs / 8; b += 32) {
      ulong i = ulong(group.x) * (p.inputs / 8) + b;
      uint word = codes[i];
      half scale = scales[i / 8], bias = half(-7.5f * float(scale));
      for (uint j = 0; j < 8; ++j) {
        half w = half((word >> (4 * j)) & 15) * scale + bias;
        sum += float(w) * float(x[b * 8 + j]);
      }
    }
    sum = simd_sum(sum);
  }
  if (lane == 0) {
    ulong index = ulong(group.y) * p.stride + p.offset + group.x;
    if (p.gated) sum *= splash_silu(float(gate[index]));
    scaled_write(out, index, sum, p.fp32);
  }
}

// One simdgroup computes a 32 x 32 tile of W times X^T. Each decoded
// pair is reused across 32 prompt rows. Only the register tile expands.
kernel void scaled_prefill(device const half *z [[buffer(0)]], device const uint *codes [[buffer(1)]],
                           device const half *factors [[buffer(2)]], device const half *scales [[buffer(3)]],
                           device const bfloat *gate [[buffer(4)]], device uchar *out [[buffer(5)]],
                           constant ScaledParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const auto l = sgmatrix::lane_map(lane);
  const uint first = group.x * 32 + l.fm, row = group.y * 32 + l.fn;
  constexpr float gain[4] = {0.62f, 0.86f, 1.12f, 1.48f};
  device const half *r = factors + p.inputs;
  device const uchar *gains = reinterpret_cast<device const uchar *>(r + p.outputs);
  float2 sums[4][4] = {};
  for (uint b = 0; b < p.inputs / 16; ++b) {
    half2 w[4][2];
    for (uint m = 0; m < 4; ++m) {
      uint col = min(first + 8 * m, p.outputs - 1);
      ulong i = ulong(col) * (p.inputs / 16) + b;
      uint word = codes[i];
      float factor = gain[(gains[i / 4] >> (2 * (b % 4))) & 3] * float(scales[i / 8]) * float(r[col]);
      for (uint h = 0; h < 2; ++h) {
        // The same interleaved pairs as scaled_rotate writes.
        half2 pair = as_type<half2>((word << (l.fn + h * 8)) & 0xc000c000u);
        w[m][h] = half2(float2(pair) * (0.5f * factor));
      }
    }
    for (uint n = 0; n < 4; ++n) {
      for (uint h = 0; h < 2; ++h) {
        half2 x;
        for (uint j = 0; j < 2; ++j) {
          uint t = min(row + 8 * n + j, p.rows - 1);
          x[j] = z[ulong(16 * b + 8 * h + l.fm) * p.rows + t];
        }
        for (uint m = 0; m < 4; ++m) sgmatrix::mma_acc(sums[m][n], w[m][h], x);
      }
    }
  }
  for (uint m = 0; m < 4; ++m) {
    uint col = first + 8 * m;
    if (col >= p.outputs) continue;
    for (uint n = 0; n < 4; ++n) {
      for (uint j = 0; j < 2; ++j) {
        uint t = row + 8 * n + j;
        if (t >= p.rows) continue;
        ulong index = ulong(t) * p.stride + p.offset + col;
        float value = sums[m][n][j];
        if (p.gated) value *= splash_silu(float(gate[index]));
        scaled_write(out, index, value, p.fp32);
      }
    }
  }
}
