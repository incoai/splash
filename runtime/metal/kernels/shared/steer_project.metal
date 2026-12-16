#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"

// A threadgroup's sum of each thread's `value`, reduced in threadgroup memory.
inline float steer_reduce(float value, uint tid, threadgroup float *partial) {
  partial[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = STEER_THREADS / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      partial[tid] += partial[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return partial[0];
}

// A layer's residual row projected off one unit-norm direction
// (metal/abi/Steering.h, ops::Steering): h <- h - alpha (h . d) d. A
// threadgroup a row; the row's dot product is reduced in threadgroup memory,
// then every thread subtracts its columns' share. fp32 throughout, as the
// residual stream is.
inline void steer_row_f32(device float *h, device const float *direction, uint hidden, float alpha, uint tid,
                          threadgroup float *partial) {
  float dot = 0.0f;
  for (uint column = tid; column < hidden; column += STEER_THREADS)
    dot += h[column] * direction[column];
  const float coefficient = alpha * steer_reduce(dot, tid, partial);
  for (uint column = tid; column < hidden; column += STEER_THREADS)
    h[column] -= coefficient * direction[column];
}

// The companion attention output writer (o_proj / wo_b) at the
// hyper-connection fold site, whose rows are bf16: read each row in fp32,
// project it off the unit-norm direction, write the bf16 result back.
inline void steer_row_bf16(device bfloat *h, device const float *direction, uint hidden, float alpha, uint tid,
                           threadgroup float *partial) {
  float dot = 0.0f;
  for (uint column = tid; column < hidden; column += STEER_THREADS)
    dot += float(h[column]) * direction[column];
  const float coefficient = alpha * steer_reduce(dot, tid, partial);
  for (uint column = tid; column < hidden; column += STEER_THREADS)
    h[column] = bfloat(float(h[column]) - coefficient * direction[column]);
}

// A hyper-connection fold's streams (fp32 [streams][hidden] a row): h is the
// mean over the stream copies; every copy subtracts alpha * (h . d) d, so the
// mean shifts by exactly the projection and every copy stays in step.
inline void steer_row_fold(device float *x, device const float *direction, uint streams, uint hidden, float alpha,
                           uint tid, threadgroup float *partial) {
  float dot = 0.0f;
  for (uint column = tid; column < hidden; column += STEER_THREADS) {
    float mean = 0.0f;
    for (uint stream = 0; stream < streams; ++stream)
      mean += x[ulong(stream) * hidden + column];
    mean /= float(streams);
    dot += mean * direction[column];
  }
  const float coefficient = alpha * steer_reduce(dot, tid, partial);
  for (uint column = tid; column < hidden; column += STEER_THREADS) {
    const float delta = coefficient * direction[column];
    for (uint stream = 0; stream < streams; ++stream)
      x[ulong(stream) * hidden + column] -= delta;
  }
}

kernel void steer_project_f32(device float *rows [[buffer(0)]],
                              device const float *direction [[buffer(1)]],
                              constant SteerParams &p [[buffer(2)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float partial[STEER_THREADS];
  steer_row_f32(rows + ulong(row) * p.hidden, direction, p.hidden, p.alpha, tid, partial);
}

kernel void steer_project_bf16(device bfloat *rows [[buffer(0)]],
                               device const float *direction [[buffer(1)]],
                               constant SteerParams &p [[buffer(2)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float partial[STEER_THREADS];
  steer_row_bf16(rows + ulong(row) * p.hidden, direction, p.hidden, p.alpha, tid, partial);
}

kernel void steer_fold_f32(device float *streams [[buffer(0)]],
                           device const float *direction [[buffer(1)]],
                           constant SteerFoldParams &p [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float partial[STEER_THREADS];
  steer_row_fold(streams + ulong(row) * p.streams * p.hidden, direction, p.streams, p.hidden, p.alpha, tid, partial);
}

// The same three with each row's share of the strength (`scales`, a step
// whose requests name different strengths): a row of share 0 is left as it
// is, bit for bit.
kernel void steer_project_f32_rows(device float *rows [[buffer(0)]],
                                   device const float *direction [[buffer(1)]],
                                   device const float *scales [[buffer(2)]],
                                   constant SteerParams &p [[buffer(3)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows || scales[row] == 0.0f)
    return;
  threadgroup float partial[STEER_THREADS];
  steer_row_f32(rows + ulong(row) * p.hidden, direction, p.hidden, p.alpha * scales[row], tid, partial);
}

kernel void steer_project_bf16_rows(device bfloat *rows [[buffer(0)]],
                                    device const float *direction [[buffer(1)]],
                                    device const float *scales [[buffer(2)]],
                                    constant SteerParams &p [[buffer(3)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows || scales[row] == 0.0f)
    return;
  threadgroup float partial[STEER_THREADS];
  steer_row_bf16(rows + ulong(row) * p.hidden, direction, p.hidden, p.alpha * scales[row], tid, partial);
}

kernel void steer_fold_f32_rows(device float *streams [[buffer(0)]],
                                device const float *direction [[buffer(1)]],
                                device const float *scales [[buffer(2)]],
                                constant SteerFoldParams &p [[buffer(3)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows || scales[row] == 0.0f)
    return;
  threadgroup float partial[STEER_THREADS];
  steer_row_fold(streams + ulong(row) * p.streams * p.hidden, direction, p.streams, p.hidden,
                 p.alpha * scales[row], tid, partial);
}

// A decode step's row shares from its lanes' (SplashLaneRows, as the device
// lays the step out): a row takes its lane's share, a row of no lane 0.
kernel void steer_lane_scales(device const SplashLaneRows *laneRows [[buffer(0)]],
                              device const float *laneScales [[buffer(1)]],
                              device float *scales [[buffer(2)]],
                              constant SteerLaneScaleParams &p [[buffer(3)]],
                              uint row [[thread_position_in_grid]]) {
  if (row >= p.rows)
    return;
  float share = 0.0f;
  for (uint lane = 0; lane < p.lanes; ++lane) {
    const SplashLaneRows rows = laneRows[lane];
    if (row >= rows.first && row < rows.first + rows.rows)
      share = laneScales[lane];
  }
  scales[row] = share;
}
