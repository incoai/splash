#include "metal/abi/KernelABI.h"

// A layer's residual rows projected off one unit-norm direction
// (metal/abi/Steering.h, ops::Steering): h <- h - alpha (h . d) d, per row.
// A threadgroup a row; the row's dot product is reduced in threadgroup memory,
// then every thread subtracts its columns' share. fp32 throughout, as the
// residual stream is.
kernel void steer_project_f32(device float *rows [[buffer(0)]],
                              device const float *direction [[buffer(1)]],
                              constant SteerParams &p [[buffer(2)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  device float *h = rows + ulong(row) * p.hidden;
  float dot = 0.0f;
  for (uint column = tid; column < p.hidden; column += STEER_THREADS)
    dot += h[column] * direction[column];
  threadgroup float partial[STEER_THREADS];
  partial[tid] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = STEER_THREADS / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      partial[tid] += partial[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float coefficient = p.alpha * partial[0];
  for (uint column = tid; column < p.hidden; column += STEER_THREADS)
    h[column] -= coefficient * direction[column];
}

// The companion attention output writer (o_proj / wo_b) at the
// hyper-connection fold site, whose rows are bf16: read each row in fp32,
// project it off the unit-norm direction, write the bf16 result back.
kernel void steer_project_bf16(device bfloat *rows [[buffer(0)]],
                               device const float *direction [[buffer(1)]],
                               constant SteerParams &p [[buffer(2)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  device bfloat *h = rows + ulong(row) * p.hidden;
  float dot = 0.0f;
  for (uint column = tid; column < p.hidden; column += STEER_THREADS)
    dot += float(h[column]) * direction[column];
  threadgroup float partial[STEER_THREADS];
  partial[tid] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = STEER_THREADS / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      partial[tid] += partial[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float coefficient = p.alpha * partial[0];
  for (uint column = tid; column < p.hidden; column += STEER_THREADS)
    h[column] = bfloat(float(h[column]) - coefficient * direction[column]);
}

// A hyper-connection fold's streams (fp32 [rows][streams][hidden]): h is the
// mean over the stream copies; every copy subtracts alpha * (h . d) d, so the
// mean shifts by exactly the projection and every copy stays in step.
kernel void steer_fold_f32(device float *streams [[buffer(0)]],
                           device const float *direction [[buffer(1)]],
                           constant SteerFoldParams &p [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  device float *x = streams + ulong(row) * p.streams * p.hidden;
  float dot = 0.0f;
  for (uint column = tid; column < p.hidden; column += STEER_THREADS) {
    float mean = 0.0f;
    for (uint stream = 0; stream < p.streams; ++stream)
      mean += x[ulong(stream) * p.hidden + column];
    mean /= float(p.streams);
    dot += mean * direction[column];
  }
  threadgroup float partial[STEER_THREADS];
  partial[tid] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = STEER_THREADS / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      partial[tid] += partial[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float coefficient = p.alpha * partial[0];
  for (uint column = tid; column < p.hidden; column += STEER_THREADS) {
    const float delta = coefficient * direction[column];
    for (uint stream = 0; stream < p.streams; ++stream)
      x[ulong(stream) * p.hidden + column] -= delta;
  }
}
