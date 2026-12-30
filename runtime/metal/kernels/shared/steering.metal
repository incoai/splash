// Modified for activation steering. See NOTICE.
#include "metal/abi/KernelABI.h"

constant uint kSteeringWidth [[function_constant(STEERING_CONSTANT_WIDTH)]];

static_assert(kSteeringColumns % kSteeringWide == 0 && kSteeringWide % kSteeringNarrow == 0 &&
              kSteeringNarrow % kSteeringSimd == 0, "private rows and logical SIMD groups tile exactly");
enum : uint { kSteeringDots = kSteeringWide / kSteeringSimd };

// Stage a per-lane skip for a residual epilogue. Never split the projection
// for a neighbouring request: rounding the branch before the add would
// change its output. Only a selected lane gets a separate BF16 branch.
kernel void steer_mixer_residual(device const bfloat *input [[buffer(0)]],
                                 device bfloat *activations [[buffer(1)]],
                                 device const SplashLaneRows *layout [[buffer(2)]],
                                 constant SteeringResidualParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint2 grid [[threadgroups_per_grid]],
                                 uint2 tid [[thread_position_in_threadgroup]],
                                 uint2 threads [[threads_per_threadgroup]]) {
  const bool active = (p.active >> group.y) & 1;
  if (p.join && !active) return;
  const SplashLaneRows lr = layout[group.y];
  if (!lr.rows || lr.first >= p.rows || lr.rows > p.rows - lr.first) return;
  for (ulong i = group.x; i < (p.last ? 1u : lr.rows); i += grid.x) {
    const ulong row = lr.first + (p.last ? lr.rows - 1 : i);
    const ulong dst = p.last ? group.y : row;
    for (uint col = tid.x; col < p.hidden; col += threads.x) {
      const ulong target = dst * p.hidden + col;
      const bfloat skip = input[row * p.hidden + col];
      if (p.join) activations[target] = bfloat(float(activations[target]) + float(skip));
      else activations[target] = active ? bfloat(0) : skip;
    }
  }
}

// Preserve the original left-to-right order across SIMD groups, even if a
// pipeline with a smaller threadgroup had to fill the partials in waves.
inline float steer_sum(threadgroup float *dots, uint tid) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float sum = 0.f;
    for (uint w = 0; w < kSteeringDots; ++w) sum += dots[w];
    dots[0] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return dots[0];
}

template <uint threads, typename T>
inline float steer_dot(device const T *x, device const bfloat *direction, threadgroup float *dots,
                       uint hidden, uint tid, uint lane, uint simd) {
  for (uint base = 0; base < kSteeringWide; base += threads) {
    float partial = 0.f;
    for (uint col = tid + base; col < hidden; col += kSteeringWide)
      partial += float(x[col]) * float(direction[col]);
    const float warp = simd_sum(partial);
    if (!lane) dots[simd + base / kSteeringSimd] = warp;
  }
  return steer_sum(dots, tid);
}

template <uint threads, typename T>
inline void steer_one_row(device T *x, device const bfloat *direction, threadgroup float *dots,
                          uint hidden, float proj, float add, uint tid, uint lane, uint simd) {
  const float dot = proj == 0.f ? 0.f :
      steer_dot<threads>(x, direction, dots, hidden, tid, lane, simd);
  for (uint col = tid; col < hidden; col += threads) {
    const float u = float(direction[col]);
    x[col] = T(float(x[col]) - proj * dot * u + add * u);
  }
}

template <typename T>
inline void steer_dispatch(device T *x, device const bfloat *direction,
                           threadgroup float *dots, uint hidden, float proj, float add,
                           uint tid, uint lane, uint simd, uint threads) {
  if (threads == kSteeringWide)
    steer_one_row<kSteeringWide, T>(x, direction, dots, hidden, proj, add, tid, lane, simd);
  else if (threads == kSteeringNarrow)
    steer_one_row<kSteeringNarrow, T>(x, direction, dots, hidden, proj, add, tid, lane, simd);
}

kernel void steer_bf16_rows(device bfloat *activations [[buffer(0)]],
                            device const bfloat *direction [[buffer(1)]],
                            constant SteeringParams &p [[buffer(2)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint threads [[threads_per_threadgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float warp_dots[kSteeringDots];
  steer_dispatch(activations + ulong(row) * p.hidden, direction, warp_dots, p.hidden,
                 p.proj_scale, p.add_scale, tid, simd_lane, simd_id, threads);
}

kernel void steer_f32_rows(device float *activations [[buffer(0)]],
                           device const bfloat *direction [[buffer(1)]],
                           constant SteeringParams &p [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint threads [[threads_per_threadgroup]],
                           uint simd_id [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float warp_dots[kSteeringDots];
  steer_dispatch(activations + ulong(row) * p.hidden, direction, warp_dots, p.hidden,
                 p.proj_scale, p.add_scale, tid, simd_lane, simd_id, threads);
}

kernel void steer_bf16_lane_rows(device bfloat *activations [[buffer(0)]],
                                 device const bfloat *direction [[buffer(1)]],
                                 device const SplashLaneRows *lane_rows [[buffer(2)]],
                                 constant SteeringLaneParams &p [[buffer(3)]],
                                 uint row_in_stream [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const uint token = row_in_stream / p.streams;
  const SplashLaneRows lr = lane_rows[p.lane];
  if (token >= p.lane_cap || token >= lr.rows || lr.first >= p.capacity || token >= p.capacity - lr.first)
    return;
  threadgroup float warp_dots[kSteeringDots];
  const ulong row = ulong(lr.first) * p.streams + row_in_stream;
  steer_dispatch(activations + row * p.hidden, direction, warp_dots, p.hidden,
                 p.proj_scale, p.add_scale, tid, simd_lane, simd_id, threads);
}

kernel void steer_f32_lane_rows(device float *activations [[buffer(0)]],
                                device const bfloat *direction [[buffer(1)]],
                                device const SplashLaneRows *lane_rows [[buffer(2)]],
                                constant SteeringLaneParams &p [[buffer(3)]],
                                uint row_in_stream [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint threads [[threads_per_threadgroup]],
                                uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const uint token = row_in_stream / p.streams;
  const SplashLaneRows lr = lane_rows[p.lane];
  if (token >= p.lane_cap || token >= lr.rows || lr.first >= p.capacity || token >= p.capacity - lr.first)
    return;
  threadgroup float warp_dots[kSteeringDots];
  const ulong row = ulong(lr.first) * p.streams + row_in_stream;
  steer_dispatch(activations + row * p.hidden, direction, warp_dots, p.hidden,
                 p.proj_scale, p.add_scale, tid, simd_lane, simd_id, threads);
}

// Specialize the trip count, not the model or the number of directions.
// A tid-dependent bound stops the compiler keeping this private tile in
// registers. Retain a bounds check only for the final partial stripe.
template <uint threads>
inline bool steer_valid(uint col) {
  return kSteeringWidth % threads == 0 || col < kSteeringWidth;
}

template <uint threads, typename T>
inline void steer_private(device T *x, device const bfloat *thread *directions,
                          constant SteeringSequenceParams &p, threadgroup float *dots,
                          uint tid, uint lane, uint simd) {
  const uint cols = (kSteeringWidth + threads - 1) / threads;
  T values[kSteeringColumns / threads];
  for (uint j = 0; j < cols; ++j) {
    const uint col = tid + j * threads;
    if (steer_valid<threads>(col)) values[j] = x[col];
  }
  // Round to the activation type after *each* update, including an
  // additive tail. Pre-summing directions is not bitwise equivalent.
  for (uint i = 0; i < p.count; ++i) {
    device const bfloat *dir = directions[i];
    const float proj = p.proj[i];
    float dot = 0.f;
    if (proj != 0.f) {
      // Each SIMD group owns the same columns regardless of batch shape.
      // A narrow launch evaluates the 16 partial sums in four waves.
      constexpr uint waves = kSteeringWide / threads;
      float partial[waves] = {};
      for (uint j = 0; j < cols; ++j) {
        const uint col = tid + j * threads;
        if (steer_valid<threads>(col)) partial[j % waves] += float(values[j]) * float(dir[col]);
      }
      // All groups must finish reading the previous broadcast before reuse.
      if (i) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint w = 0; w < waves; ++w) {
        const float warp = simd_sum(partial[w]);
        if (!lane) dots[simd + w * (threads / kSteeringSimd)] = warp;
      }
      dot = steer_sum(dots, tid);
    }
    for (uint j = 0; j < cols; ++j) {
      const uint col = tid + j * threads;
      if (!steer_valid<threads>(col)) continue;
      const float u = float(dir[col]);
      values[j] = T(float(values[j]) - proj * dot * u + p.add[i] * u);
    }
  }
  for (uint j = 0; j < cols; ++j) {
    const uint col = tid + j * threads;
    if (steer_valid<threads>(col)) x[col] = values[j];
  }
}

template <typename T>
kernel void steer_sequence(device T *activations [[buffer(0)]],
                           device const bfloat *d0 [[buffer(1)]],
                           device const bfloat *d1 [[buffer(2)]],
                           device const bfloat *d2 [[buffer(3)]],
                           device const bfloat *d3 [[buffer(4)]],
                           device const bfloat *d4 [[buffer(5)]],
                           device const bfloat *d5 [[buffer(6)]],
                           device const bfloat *d6 [[buffer(7)]],
                           device const bfloat *d7 [[buffer(8)]],
                           device const SplashLaneRows *layout [[buffer(9)]],
                           constant SteeringSequenceParams &p [[buffer(10)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint threads [[threads_per_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
  if (group >= p.rows || kSteeringWidth != p.hidden || p.hidden > kSteeringColumns ||
      p.count > kSteeringDirections) return;
  ulong row = group;
  if (p.streams) {
    const SplashLaneRows lr = layout[p.lane];
    const uint token = group / p.streams;
    if (token >= lr.rows || lr.first >= p.capacity || token >= p.capacity - lr.first) return;
    row += ulong(lr.first) * p.streams;
  }
  device const bfloat *directions[kSteeringDirections] = {d0, d1, d2, d3, d4, d5, d6, d7};
  threadgroup float dots[kSteeringDots];
  device T *x = activations + row * p.hidden;
  if (threads == kSteeringWide)
    steer_private<kSteeringWide>(x, directions, p, dots, tid, lane, simd);
  else if (threads == kSteeringNarrow)
    steer_private<kSteeringNarrow>(x, directions, p, dots, tid, lane, simd);
}

template [[host_name("steer_bf16_sequence")]] kernel decltype(steer_sequence<bfloat>) steer_sequence<bfloat>;
template [[host_name("steer_f32_sequence")]] kernel decltype(steer_sequence<float>) steer_sequence<float>;
