#include "metal/abi/DeltaProduct.h"

using namespace metal;

// Input rows follow the previous chunk's last three raw projection rows.
// Round the convolution's SiLU output before normalizing the query and keys.
kernel void delta_conv(device const bfloat *x [[buffer(0)]],
                       device const bfloat *history [[buffer(1)]],
                       device const bfloat *weights [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant DeltaConvParams &p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint column = group.x * p.head_width + tid;
  float sum = 0;
  for (uint j = 0; j < GDP_TAPS; ++j) {
    const uint row = group.y + j;
    const float value = row < GDP_TAPS - 1 ? float(history[row * p.width + column])
                                           : float(x[(row - (GDP_TAPS - 1)) * p.width + column]);
    sum += value * float(weights[column * GDP_TAPS + j]);
  }
  float value = float(bfloat(sum / (1.0f + exp(-sum))));
  if (p.query_scale != 0.0f) {
    threadgroup float partial[GDP_KEY / 32];
    const float square = simd_sum(value * value);
    if (!lane) partial[sg] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm = partial[0] + partial[1] + partial[2] + partial[3];
    value *= p.query_scale * rsqrt(norm + 1e-6f);
  }
  out[group.y * p.width + column] = value;
}

// A thread owns all taps of a column and can advance them in place.
kernel void delta_carry(device const bfloat *x [[buffer(0)]],
                        device bfloat *history [[buffer(1)]],
                        constant DeltaConvParams &p [[buffer(2)]],
                        uint column [[thread_position_in_grid]]) {
  // Write slot zero last: it holds the preceding command's carry.
  for (uint slot = p.snapshots; slot-- > 0;) {
    const uint end = p.rows - p.snapshots + 1 + slot;
    for (uint j = 0; j < GDP_TAPS - 1; ++j) {
      const uint row = end + j;
      history[(slot * (GDP_TAPS - 1) + j) * p.width + column] =
          row < GDP_TAPS - 1 ? history[row * p.width + column] : x[(row - (GDP_TAPS - 1)) * p.width + column];
    }
  }
}

// One simdgroup owns a column of a head's state. Only the first reflection
// applies the token's decay and only the last reads the updated state.
kernel void delta_product(device const float4 *query [[buffer(0)]],
                          device const float4 *key [[buffer(1)]],
                          device const float *value [[buffer(2)]],
                          device const bfloat *strength [[buffer(3)]],
                          device const bfloat *decay [[buffer(4)]],
                          device const bfloat *log_a [[buffer(5)]],
                          device const bfloat *bias [[buffer(6)]],
                          device float4 *state [[buffer(7)]],
                          device float *out [[buffer(8)]],
                          constant DeltaScanParams &p [[buffer(9)]],
                          uint tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint column = tid / 32;
  const uint head = column / GDP_VALUE, v = column % GDP_VALUE;
  float4 memory = state[tid];
  const float a = -exp(float(log_a[head]));
  for (uint t = 0; t < p.rows; ++t) {
    const uint r = t * GDP_HEADS + head;
    const float dt = float(decay[r]) + float(bias[head]);
    memory *= exp(a * (max(dt, 0.0f) + (abs(dt) > 10.0f ? exp(-abs(dt)) : log(1.0f + exp(-abs(dt))))));
    for (uint j = 0; j < GDP_STEPS; ++j) {
      const uint step = r * GDP_STEPS + j;
      const float4 k = key[step * 32 + lane];
      const float prediction = simd_sum(dot(k, memory));
      const float beta = 1.0f / (1.0f + exp(-float(strength[step])));
      memory += k * (beta * (value[step * GDP_VALUE + v] - prediction));
    }
    const float result = simd_sum(dot(query[r * 32 + lane], memory));
    if (!lane) out[r * GDP_VALUE + v] = result;
    if (t >= p.rows - p.snapshots)
      state[(t - (p.rows - p.snapshots)) * (GDP_OUTPUT * GDP_KEY / 4) + tid] = memory;
  }
}

kernel void delta_gate(device const float *rows [[buffer(0)]],
                       device const bfloat *gate [[buffer(1)]],
                       device const bfloat *norm [[buffer(2)]],
                       device bfloat *out [[buffer(3)]],
                       uint tid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[GDP_VALUE / 32];
  const float g = float(gate[tid]);
  const float value = rows[tid] * float(bfloat(g / (1.0f + exp(-g))));
  const float sum = simd_sum(value * value);
  if (!lane) partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = rsqrt((partial[0] + partial[1]) / GDP_VALUE + 1e-5f);
  out[tid] = bfloat(value * inverse * float(norm[tid % GDP_OUTPUT]));
}
