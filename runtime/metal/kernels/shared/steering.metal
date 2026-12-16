#include "metal/abi/KernelABI.h"

constant constexpr uint kSteeringThreads = 256u;

// One threadgroup per row: optionally removes `proj_scale * dot(x, u) * u` and
// adds `add_scale * u` in place on bf16 or fp32 activations (ops::Steering).
template <typename T>
inline void steer_one_row(device T *x, device const bfloat *direction,
                          threadgroup float *warp_dots,
                          uint hidden, float proj_scale, float add_scale,
                          uint tid, uint simd_lane, uint simd_id) {
  float total_dot = 0.0f;
  if (proj_scale != 0.0f) {
    float partial = 0.0f;
    for (uint col = tid; col < hidden; col += kSteeringThreads) {
      partial += float(x[col]) * float(direction[col]);
    }
    const float warp_sum = simd_sum(partial);
    if (simd_lane == 0u) {
      warp_dots[simd_id] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float acc = 0.0f;
      for (uint w = 0u; w < 8u; ++w) {
        acc += warp_dots[w];
      }
      warp_dots[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total_dot = warp_dots[0];
  }

  for (uint col = tid; col < hidden; col += kSteeringThreads) {
    const float u = float(direction[col]);
    const float v = float(x[col]) - proj_scale * total_dot * u + add_scale * u;
    x[col] = T(v);
  }
}

kernel void steer_bf16_rows(device bfloat *activations [[buffer(0)]],
                            device const bfloat *direction [[buffer(1)]],
                            constant SteeringParams &p [[buffer(2)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float warp_dots[8];
  steer_one_row(activations + ulong(row) * p.hidden, direction, warp_dots,
                p.hidden, p.proj_scale, p.add_scale, tid, simd_lane, simd_id);
}

kernel void steer_f32_rows(device float *activations [[buffer(0)]],
                           device const bfloat *direction [[buffer(1)]],
                           constant SteeringParams &p [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint simd_id [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float warp_dots[8];
  steer_one_row(activations + ulong(row) * p.hidden, direction, warp_dots,
                p.hidden, p.proj_scale, p.add_scale, tid, simd_lane, simd_id);
}

kernel void steer_bf16_lane_rows(device bfloat *activations [[buffer(0)]],
                                 device const bfloat *direction [[buffer(1)]],
                                 device const SplashLaneRows *lane_rows [[buffer(2)]],
                                 constant SteeringLaneParams &p [[buffer(3)]],
                                 uint row_in_lane [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const SplashLaneRows lr = lane_rows[p.lane];
  if (row_in_lane >= p.lane_cap || row_in_lane >= lr.rows)
    return;
  threadgroup float warp_dots[8];
  steer_one_row(activations + ulong(lr.first + row_in_lane) * p.hidden,
                direction, warp_dots, p.hidden, p.proj_scale, p.add_scale,
                tid, simd_lane, simd_id);
}

kernel void steer_f32_lane_rows(device float *activations [[buffer(0)]],
                                device const bfloat *direction [[buffer(1)]],
                                device const SplashLaneRows *lane_rows [[buffer(2)]],
                                constant SteeringLaneParams &p [[buffer(3)]],
                                uint row_in_stream [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const uint streams = p.reserved ? p.reserved : 1u;
  const uint row_in_lane = row_in_stream / streams;
  const uint stream = row_in_stream % streams;
  const SplashLaneRows lr = lane_rows[p.lane];
  if (row_in_lane >= p.lane_cap || row_in_lane >= lr.rows)
    return;
  threadgroup float warp_dots[8];
  const ulong row_idx = ulong(lr.first + row_in_lane) * streams + stream;
  steer_one_row(activations + row_idx * p.hidden,
                direction, warp_dots, p.hidden, p.proj_scale, p.add_scale,
                tid, simd_lane, simd_id);
}
