#include "metal/abi/LatentExperts.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float text_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// A small projection, including the gates of fewer than 128 outputs.
// Keep the vocabulary and router logits in fp32.
template<class T>
inline void text_project(device const bfloat4 *x, device const bfloat4 *weight, device T *y,
                         constant TextProjectionParams &p, uint2 group, uint lane, uint sg) {
  const uint column = group.x * 8 + sg;
  if (column >= p.outputs) return;
  const uint width = p.inputs / 4;
  float sum = 0;
  for (uint j = lane; j < width; j += 32)
    sum += dot(float4(x[group.y * width + j]), float4(weight[column * width + j]));
  sum = simd_sum(sum);
  if (!lane) y[group.y * p.outputs + column] = T(sum);
}

#define TEXT_PROJECT(name, type) \
kernel void name(device const bfloat4 *x [[buffer(0)]], device const bfloat4 *weight [[buffer(1)]], \
                 device type *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { text_project(x, weight, y, p, g, lane, sg); }
TEXT_PROJECT(text_project_bf16, bfloat)
TEXT_PROJECT(text_project_f32, float)

kernel void wide_embed(device const uint *tokens [[buffer(0)]], device const bfloat *table [[buffer(1)]],
                       device float *streams [[buffer(2)]], uint2 tid [[thread_position_in_grid]]) {
  const float value = float(table[tokens[tid.y] * WIDE_WIDTH + tid.x]);
  for (uint j = 0; j < 3; ++j) streams[(tid.y * 3 + j) * WIDE_WIDTH + tid.x] = value;
}

inline float text_reduce(float sum, threadgroup float *partial, uint lane, uint sg) {
  const float local = simd_sum(sum);
  if (!lane) partial[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = 0;
  for (uint j = 0; j < 8; ++j) result += partial[j];
  return result;
}

kernel void wide_read_norm(device const float *streams [[buffer(0)]], device const bfloat *read [[buffer(1)]],
                           device const bfloat *norm [[buffer(2)]], device bfloat *x [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float values[WIDE_WIDTH / 256];
  float square = 0;
  for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
    float sum = 0;
    for (uint j = 0; j < 3; ++j)
      sum += text_sigmoid(float(read[j])) * streams[(row * 3 + j) * WIDE_WIDTH + i * 256 + tid];
    values[i] = float(bfloat(sum));
    square += values[i] * values[i];
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
    const uint c = i * 256 + tid;
    x[row * WIDE_WIDTH + c] = bfloat(values[i] * scale * float(norm[c]));
  }
}

kernel void wide_write(device float *streams [[buffer(0)]], device const bfloat *update [[buffer(1)]],
                       device const bfloat *write [[buffer(2)]], device const bfloat *retain [[buffer(3)]],
                       uint2 tid [[thread_position_in_grid]]) {
  const float y = float(update[tid.y * WIDE_WIDTH + tid.x]);
  for (uint i = 0; i < 3; ++i) {
    const uint pos = (tid.y * 3 + i) * WIDE_WIDTH + tid.x;
    streams[pos] = streams[pos] * (1.0f - 0.1f * text_sigmoid(-float(retain[i]))) +
                   y * (2.0f * text_sigmoid(float(write[i])));
  }
}

inline float clamped_square(float x) {
  const float value = 16.0f * tanh(max(0.0f, x) / 16.0f);
  return value * value;
}

kernel void clamped_squared_relu(device bfloat *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  x[i] = bfloat(clamped_square(float(x[i])));
}

kernel void shared_routed_sum(device bfloat *shared [[buffer(0)]], device const bfloat *routed [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
  shared[i] = bfloat(float(shared[i]) + float(routed[i]));
}

// Bias chooses the routes. The normalized mixture uses the unbiased scores.
kernel void latent_routes(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                          device uint *experts [[buffer(2)]], device float *weights [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float scores[LATENT_EXPERTS / 32];
  for (uint i = 0; i < LATENT_EXPERTS / 32; ++i) {
    const uint e = i * 32 + lane;
    scores[i] = text_sigmoid(logits[row * LATENT_EXPERTS + e]) + bias[e];
  }
  float sum = 0;
  uint route[LATENT_ROUTES];
  float probability[LATENT_ROUTES];
  for (uint j = 0; j < LATENT_ROUTES; ++j) {
    float best = -INFINITY;
    uint expert = 0;
    for (uint i = 0; i < LATENT_EXPERTS / 32; ++i) {
      if (scores[i] > best) {
        best = scores[i];
        expert = i * 32 + lane;
      }
    }
    const float largest = simd_max(best);
    const uint index = simd_min(best == largest ? expert : LATENT_EXPERTS);
    route[j] = index;
    probability[j] = text_sigmoid(logits[row * LATENT_EXPERTS + index]);
    sum += probability[j];
    if (lane == index % 32) scores[index / 32] = -INFINITY;
  }
  if (lane < LATENT_ROUTES) {
    experts[row * LATENT_ROUTES + lane] = route[lane];
    weights[row * LATENT_ROUTES + lane] = 3.16f * probability[lane] / sum;
  }
}

constant float e2m1_magnitude[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};

inline float latent_code(uint nibble) {
  const float v = e2m1_magnitude[nibble & 7];
  return nibble & 8 ? -v : v;
}

// Each byte holds two adjacent E2M1 values, low nibble first. A group of
// 32 shares one exponent byte with bias 127.
template<bool Up>
inline void latent_project(device const bfloat *x, device const uchar *packed, device const uchar *scales,
                           device const uint *route, device bfloat *out, uint2 group, uint lane, uint sg) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  const uint column = group.x * 8 + sg;
  const uint row = route[group.y] * outputs + column;
  const uint input = (Up ? group.y / LATENT_ROUTES : group.y) * inputs;
  float dot = 0;
  for (uint j = lane; j < inputs / 2; j += 32) {
    const uint code = packed[row * (inputs / 2) + j];
    const uint e = scales[row * (inputs / 32) + j / 16];
    const float scale = as_type<float>(e << 23);
    dot += scale * (latent_code(code) * float(x[input + 2 * j]) +
                    latent_code(code >> 4) * float(x[input + 2 * j + 1]));
  }
  const float value = simd_sum(dot);
  if (!lane) out[group.y * outputs + column] = Up ? bfloat(clamped_square(float(bfloat(value)))) : bfloat(value);
}

#define LATENT_PROJECT(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *route [[buffer(3)]], \
                 device bfloat *y [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  latent_project<up>(x, weight, scale, route, y, g, lane, sg); }
LATENT_PROJECT(latent_expand, true)
LATENT_PROJECT(latent_contract, false)

kernel void latent_combine(device const bfloat *values [[buffer(0)]], device const float *weights [[buffer(1)]],
                           device const bfloat *norm [[buffer(2)]], device bfloat *out [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float result[LATENT_WIDTH / 256];
  float square = 0;
  for (uint i = 0; i < LATENT_WIDTH / 256; ++i) {
    float sum = 0;
    for (uint j = 0; j < LATENT_ROUTES; ++j) {
      const uint route = row * LATENT_ROUTES + j;
      sum += weights[route] * float(values[route * LATENT_WIDTH + i * 256 + tid]);
    }
    result[i] = float(bfloat(sum));
    square += result[i] * result[i];
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / LATENT_WIDTH + 1e-5f);
  for (uint i = 0; i < LATENT_WIDTH / 256; ++i)
    out[row * LATENT_WIDTH + i * 256 + tid] = bfloat(result[i] * scale * float(norm[i * 256 + tid]));
}

// Group routes by expert. The sorted list is shared by the two projections.
// Only the last tile of each expert can have unfilled rows.
constant uint kExpertRows = 16;
constant uint kExpertColumns = 64;
constant uint kExpertK = 64;
constant uint kExpertThreads = 128;

kernel void latent_group(device const uint *routes [[buffer(0)]], device uint *tiles [[buffer(1)]],
                         constant uint &count [[buffer(2)]], uint expert [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint tops[LATENT_EXPERTS / 32];
  uint matches = 0;
  for (uint i = 0; i < count; ++i) matches += routes[i] == expert;
  const uint blocks = (matches + kExpertRows - 1) / kExpertRows;
  const uint inclusive = simd_prefix_inclusive_sum(blocks);
  if (lane == 31) tops[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint start = inclusive - blocks;
  for (uint j = 0; j < sg; ++j) start += tops[j];
  if (!expert) {
    uint total = 0;
    for (uint j = 0; j < LATENT_EXPERTS / 32; ++j) total += tops[j];
    tiles[0] = total;
  }
  if (!blocks) return;
  device uint *indices = tiles + 1 + start * kExpertRows;
  uint dest = 0;
  for (uint i = 0; i < count; ++i)
    if (routes[i] == expert) indices[dest++] = i;
  for (; dest < blocks * kExpertRows; ++dest) indices[dest] = UINT_MAX;
}

struct ExpertTile {
  bfloat x[kExpertRows * kExpertK];
  bfloat w[kExpertColumns * kExpertK];
};

template<bool Up>
inline void latent_batch(device const bfloat *x, device const uchar *packed, device const uchar *scales,
                         device const uint *routes, device const uint *tiles, device bfloat *out, uint2 group,
                         uint tid, threadgroup ExpertTile &tile) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  if (group.y >= tiles[0]) return;
  device const uint *indices = tiles + 1 + group.y * kExpertRows;
  const uint expert = routes[indices[0]];
  constexpr ushort M = kExpertRows, N = kExpertColumns, K = kExpertK;
  auto a = tensor(tile.x, dextents<int, 2>{K, M}, array<int, 2>{1, K}).template slice<K, M>(0, 0);
  auto b = tensor(tile.w, dextents<int, 2>{K, N}, array<int, 2>{1, K}).template slice<K, N>(0, 0);
  constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<kExpertThreads / 32>> operation;
  auto accum = operation.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  for (ushort i = 0; i < accum.get_capacity(); ++i) accum[i] = 0;
  for (uint k = 0; k < inputs; k += K) {
    for (uint j = tid; j < M * K / 8; j += kExpertThreads) {
      const uint route = indices[j / (K / 8)];
      const uint row = Up ? route / LATENT_ROUTES : route;
      const uint base = row * inputs + k + (j % (K / 8)) * 8;
      reinterpret_cast<threadgroup uint4 *>(tile.x)[j] =
          route == UINT_MAX ? uint4(0) : *reinterpret_cast<device const uint4 *>(x + base);
    }
    for (uint j = tid; j < N * K / 8; j += kExpertThreads) {
      const uint column = group.x * N + j / (K / 8);
      const uint base = (expert * outputs + column) * inputs + k + (j % (K / 8)) * 8;
      const uint bits = *reinterpret_cast<device const uint *>(packed + base / 2);
      const float scale = as_type<float>(uint(scales[base / 32]) << 23);
      for (uint i = 0; i < 8; ++i) tile.w[j * 8 + i] = bfloat(scale * latent_code(bits >> (i * 4)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    operation.run(a, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (ushort i = 0; i < accum.get_capacity(); ++i) {
    if (!accum.is_valid_element(i)) continue;
    const auto index = accum.get_multidimensional_index(i);
    const uint route = indices[index[1]];
    if (route == UINT_MAX) continue;
    const bfloat value = bfloat(accum[i]);
    out[route * outputs + group.x * N + index[0]] = Up ? bfloat(clamped_square(float(value))) : value;
  }
}

#define LATENT_BATCH(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *routes [[buffer(3)]], \
                 device const uint *tiles [[buffer(4)]], device bfloat *y [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup ExpertTile tile; \
  latent_batch<up>(x, weight, scale, routes, tiles, y, g, tid, tile); }
LATENT_BATCH(latent_expand_batch, true)
LATENT_BATCH(latent_contract_batch, false)

// Prediction pairs the next embedding with the preceding target readout.
// Both halves have their own RMS scale.
kernel void prediction_pair(device const uint *tokens [[buffer(0)]], device const bfloat *table [[buffer(1)]],
                            device const bfloat *hidden [[buffer(2)]], device const bfloat *norm_e [[buffer(3)]],
                            device const bfloat *norm_h [[buffer(4)]], device bfloat *pair [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  device const bfloat *x = group.x ? hidden + group.y * WIDE_WIDTH : table + tokens[group.y] * WIDE_WIDTH;
  device const bfloat *norm = group.x ? norm_h : norm_e;
  float square = 0;
  for (uint c = tid; c < WIDE_WIDTH; c += 256) square += float(x[c]) * float(x[c]);
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint c = tid; c < WIDE_WIDTH; c += 256)
    pair[(2 * group.y + group.x) * WIDE_WIDTH + c] = bfloat(float(x[c]) * scale * float(norm[c]));
}

kernel void prediction_norm(device const bfloat *row [[buffer(0)]], device const bfloat *norm [[buffer(1)]],
                            device bfloat *out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float square = 0;
  for (uint c = tid; c < WIDE_WIDTH; c += 256) {
    const float x = float(row[r * WIDE_WIDTH + c]);
    square += x * x;
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint c = tid; c < WIDE_WIDTH; c += 256)
    out[r * WIDE_WIDTH + c] = bfloat(float(row[r * WIDE_WIDTH + c]) * scale * float(norm[c]));
}

kernel void prediction_argmax(device const float *logits [[buffer(0)]], device uint *out [[buffer(1)]],
                              constant uint &vocabulary [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[8];
  threadgroup uint indices[8];
  uint index = 0;
  float value = -INFINITY;
  for (uint i = tid; i < vocabulary; i += 256) {
    if (logits[i] > value) {
      value = logits[i];
      index = i;
    }
  }
  const float best = simd_max(value);
  const uint winner = simd_min(value == best ? index : UINT_MAX);
  if (!lane) {
    values[sg] = best;
    indices[sg] = winner;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    uint i = 0;
    for (uint j = 1; j < 8; ++j)
      if (values[j] > values[i] || (values[j] == values[i] && indices[j] < indices[i])) i = j;
    out[0] = indices[i];
  }
}
