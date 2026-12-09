#include "metal/abi/Hy4Forward.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>
using namespace metal;

inline float reduce_sum(float value, threadgroup float *scratch, uint lane, uint sg) {
  value = simd_sum(value);
  if (lane == 0) scratch[sg] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(lane < HY4_REDUCE_THREADS / 32 ? scratch[lane] : 0.0f);
}

inline float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }

kernel void hy4_hc_mix(device const float *streams [[buffer(0)]], device const float *fn [[buffer(1)]],
                       device const float *scale [[buffer(2)]], device const float *base [[buffer(3)]],
                       device float *mixes [[buffer(4)]], constant Hy4MixParams &p [[buffer(5)]],
                       uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = group.x, mix = group.y, width = p.hidden * HY4_HC_STREAMS;
  device const float *x = streams + ulong(row) * width, *w = fn + ulong(mix) * width;
  float squares = 0.0f, projection = 0.0f;
  // A thread's elements in order, HY4_MIX_LOADS of each operand loaded before
  // their products so the loads overlap; the sums are the per-element chain.
  uint i = tid;
  for (; i + (HY4_MIX_LOADS - 1) * HY4_REDUCE_THREADS < width; i += HY4_MIX_LOADS * HY4_REDUCE_THREADS) {
    float xs[HY4_MIX_LOADS], ws[HY4_MIX_LOADS];
    for (uint b = 0; b < HY4_MIX_LOADS; ++b) {
      xs[b] = x[i + b * HY4_REDUCE_THREADS];
      ws[b] = w[i + b * HY4_REDUCE_THREADS];
    }
    for (uint b = 0; b < HY4_MIX_LOADS; ++b) {
      squares = fma(xs[b], xs[b], squares);
      projection = fma(xs[b], ws[b], projection);
    }
  }
  for (; i < width; i += HY4_REDUCE_THREADS) {
    squares = fma(x[i], x[i], squares);
    projection = fma(x[i], w[i], projection);
  }
  threadgroup float squares_by_group[HY4_REDUCE_THREADS / 32];
  threadgroup float projection_by_group[HY4_REDUCE_THREADS / 32];
  const float inverse = rsqrt(reduce_sum(squares, squares_by_group, lane, sg) / float(width) + p.rms_epsilon);
  const float total = reduce_sum(projection, projection_by_group, lane, sg);
  if (tid == 0) {
    const bool post = mix >= HY4_HC_STREAMS;
    mixes[ulong(row) * p.mixes + mix] =
        (post ? p.post_magnitude : 1.0f) * logistic(total * inverse * scale[post] + base[mix]) + p.mix_epsilon;
  }
}

// hy4_hc_mix of a prompt chunk's rows, grid (rows): one threadgroup a row computes every mix of the row, so the
// row's streams are read once (hy4_hc_mix reads them a mix: eight times, and sums their squares each time, which at
// 2048 rows is most of its time). Each thread keeps hy4_hc_mix's chain of its elements for each mix and the
// threadgroup its reductions, so the mixes are its bits. A decode step's few rows stay on hy4_hc_mix, whose
// threadgroups each walk an eighth of this one's work.
kernel void hy4_hc_mix_rows(device const float *streams [[buffer(0)]], device const float *fn [[buffer(1)]],
                            device const float *scale [[buffer(2)]], device const float *base [[buffer(3)]],
                            device float *mixes [[buffer(4)]], constant Hy4MixParams &p [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kMixes = 2 * HY4_HC_STREAMS, kGroups = HY4_REDUCE_THREADS / 32;
  const uint row = group.x, width = p.hidden * HY4_HC_STREAMS, count = min(p.mixes, kMixes);
  device const float *x = streams + ulong(row) * width;
  float squares = 0.0f, projection[kMixes];
#pragma unroll
  for (uint m = 0; m < kMixes; ++m) projection[m] = 0.0f;
  for (uint i = tid; i < width; i += HY4_REDUCE_THREADS) {
    const float xv = x[i];
    float ws[kMixes];
#pragma unroll
    for (uint m = 0; m < kMixes; ++m) ws[m] = m < count ? fn[ulong(m) * width + i] : 0.0f;
    squares = fma(xv, xv, squares);
#pragma unroll
    for (uint m = 0; m < kMixes; ++m) projection[m] = fma(xv, ws[m], projection[m]);
  }
  // Every sum's simdgroup parts before one barrier, then hy4_hc_mix's sums of them.
  threadgroup float parts[kMixes + 1][kGroups];
  const float squares_part = simd_sum(squares);
  float projection_part[kMixes];
#pragma unroll
  for (uint m = 0; m < kMixes; ++m) projection_part[m] = simd_sum(projection[m]);
  if (lane == 0) {
    parts[kMixes][sg] = squares_part;
#pragma unroll
    for (uint m = 0; m < kMixes; ++m) parts[m][sg] = projection_part[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = rsqrt(simd_sum(lane < kGroups ? parts[kMixes][lane] : 0.0f) / float(width) + p.rms_epsilon);
#pragma unroll
  for (uint m = 0; m < kMixes; ++m) {
    const float total = simd_sum(lane < kGroups ? parts[m][lane] : 0.0f);
    if (tid == 0 && m < count) {
      const bool post = m >= HY4_HC_STREAMS;
      mixes[ulong(row) * p.mixes + m] =
          (post ? p.post_magnitude : 1.0f) * logistic(total * inverse * scale[post] + base[m]) + p.mix_epsilon;
    }
  }
}

kernel void hy4_hc_read(device const float *streams [[buffer(0)]], device const float *mixes [[buffer(1)]],
                        device float *out [[buffer(2)]], constant Hy4MixParams &p [[buffer(3)]],
                        uint2 index [[thread_position_in_grid]]) {
  if (index.x >= p.hidden) return;
  const ulong row = index.y;
  float sum = 0.0f;
  for (uint s = 0; s < HY4_HC_STREAMS; ++s)
    sum = fma(mixes[row * p.mixes + s], streams[(row * HY4_HC_STREAMS + s) * p.hidden + index.x], sum);
  out[row * p.hidden + index.x] = sum;
}

kernel void hy4_hc_write(device const float *streams [[buffer(0)]], device const float *branch [[buffer(1)]],
                         device const float *mixes [[buffer(2)]], device float *out [[buffer(3)]],
                         constant Hy4MixParams &p [[buffer(4)]], uint3 index [[thread_position_in_grid]]) {
  const uint dim = index.x, stream = index.z;
  if (dim >= p.hidden) return;
  const ulong row = index.y, at = (row * HY4_HC_STREAMS + stream) * p.hidden + dim;
  out[at] = fma(mixes[row * p.mixes + HY4_HC_STREAMS + stream], branch[row * p.hidden + dim], streams[at]);
}

// The reduction of runtime_rms over a row staged in threadgroup memory: its
// first HY4_REDUCE_THREADS threads each sum the squares of their elements in
// runtime_rms' order, and their simdgroups' sums add as reduce_sum adds them,
// so the result is runtime_rms' bit for bit whatever the threadgroup's size.
inline float staged_inverse_rms(threadgroup const float *row, uint width, float epsilon, uint tid, uint lane,
                                uint sg, threadgroup float *scratch) {
  float squares = 0.0f;
  if (tid < HY4_REDUCE_THREADS)
    for (uint i = tid; i < width; i += HY4_REDUCE_THREADS) squares = fma(row[i], row[i], squares);
  squares = simd_sum(squares);
  if (lane == 0 && sg < HY4_REDUCE_THREADS / 32) scratch[sg] = squares;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return rsqrt(simd_sum(lane < HY4_REDUCE_THREADS / 32 ? scratch[lane] : 0.0f) / float(width) + epsilon);
}

// hy4_hc_read and then runtime_rms_bf16 of its row, in one pass a row
// (HY4_FUSED_THREADS threads): the read sums stage in threadgroup memory, so
// the row is never written out, and the result matches the two kernels' bit
// for bit.
kernel void hy4_hc_read_rms(device const float *streams [[buffer(0)]], device const float *mixes [[buffer(1)]],
                            device const float *weights [[buffer(2)]], device bfloat *output [[buffer(3)]],
                            constant Hy4FusedNormParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float staged[HY4_FUSED_MAX_HIDDEN];
  threadgroup float scratch[HY4_REDUCE_THREADS / 32];
  const ulong first = ulong(row) * HY4_HC_STREAMS * p.hidden;
  float mix[HY4_HC_STREAMS];
  for (uint s = 0; s < HY4_HC_STREAMS; ++s) mix[s] = mixes[ulong(row) * p.mixes + s];
  for (uint d = tid; d < p.hidden; d += HY4_FUSED_THREADS) {
    float sum = 0.0f;
    for (uint s = 0; s < HY4_HC_STREAMS; ++s) sum = fma(mix[s], streams[first + ulong(s) * p.hidden + d], sum);
    staged[d] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = staged_inverse_rms(staged, p.hidden, p.epsilon, tid, lane, sg, scratch);
  output += ulong(row) * p.hidden;
  for (uint d = tid; d < p.hidden; d += HY4_FUSED_THREADS) output[d] = bfloat(staged[d] * inverse * weights[d]);
}

// runtime_rms_bf16_to_f32 of a row's branch and then hy4_hc_write of it into
// the four streams, in one pass a row (HY4_FUSED_THREADS threads), bit for bit
// the two kernels' result.
kernel void hy4_rms_hc_write(device const float *streams [[buffer(0)]], device const bfloat *branch [[buffer(1)]],
                             device const float *weights [[buffer(2)]], device const float *mixes [[buffer(3)]],
                             device float *out [[buffer(4)]], constant Hy4FusedNormParams &p [[buffer(5)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float staged[HY4_FUSED_MAX_HIDDEN];
  threadgroup float scratch[HY4_REDUCE_THREADS / 32];
  for (uint d = tid; d < p.hidden; d += HY4_FUSED_THREADS) staged[d] = float(branch[ulong(row) * p.hidden + d]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = staged_inverse_rms(staged, p.hidden, p.epsilon, tid, lane, sg, scratch);
  const ulong first = ulong(row) * HY4_HC_STREAMS * p.hidden;
  const uint total = HY4_HC_STREAMS * p.hidden;
  for (uint i = tid; i < total; i += HY4_FUSED_THREADS) {
    const uint s = i / p.hidden, d = i - s * p.hidden;
    const float normed = staged[d] * inverse * weights[d];
    out[first + i] = fma(mixes[ulong(row) * p.mixes + HY4_HC_STREAMS + s], normed, streams[first + i]);
  }
}

template <class In, class Out>
inline void runtime_rms(device const In *input, device const float *weights, device Out *output,
                        constant RuntimeRmsParams &p, uint row, uint tid, uint lane, uint sg,
                        threadgroup float *reduction) {
  input += ulong(row) * p.width;
  output += ulong(row) * p.width;
  float squares = 0.0f;
  for (uint i = tid; i < p.width; i += HY4_REDUCE_THREADS) squares = fma(float(input[i]), float(input[i]), squares);
  const float inverse = rsqrt(reduce_sum(squares, reduction, lane, sg) / float(p.width) + p.epsilon);
  for (uint i = tid; i < p.width; i += HY4_REDUCE_THREADS) output[i] = Out(float(input[i]) * inverse * weights[i]);
}

#define RMS_KERNEL(NAME, IN, OUT)                                                                                      \
  kernel void NAME(device const IN *input [[buffer(0)]], device const float *weights [[buffer(1)]],              \
                   device OUT *output [[buffer(2)]], constant RuntimeRmsParams &p [[buffer(3)]],                   \
                   uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],           \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {          \
    threadgroup float reduction[HY4_REDUCE_THREADS / 32];                                                          \
    runtime_rms(input, weights, output, p, row, tid, lane, sg, reduction);                                         \
  }
RMS_KERNEL(runtime_rms_f32, float, float)
RMS_KERNEL(runtime_rms_bf16, float, bfloat)
RMS_KERNEL(runtime_rms_bf16_to_f32, bfloat, float)
RMS_KERNEL(runtime_rms_bf16_to_bf16, bfloat, bfloat)
#undef RMS_KERNEL

kernel void hy4_mtp_input(device const bfloat *embedding [[buffer(0)]], device const bfloat *hidden [[buffer(1)]],
                          device const float *enorm [[buffer(2)]], device const float *hnorm [[buffer(3)]],
                          device bfloat *output [[buffer(4)]], constant RuntimeRmsParams &p [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reduction[HY4_REDUCE_THREADS / 32];
  device const bfloat *input = (group.y ? hidden : embedding) + ulong(group.x) * p.width;
  device const float *weights = group.y ? hnorm : enorm;
  device bfloat *dest = output + (2 * ulong(group.x) + group.y) * p.width;
  runtime_rms(input, weights, dest, p, 0, tid, lane, sg, reduction);
}

template <class Residual>
inline void mtp_residual(device const bfloat *branch, device const float *norm, device const Residual *residual,
                         device float *output, constant RuntimeRmsParams &p, uint row, uint tid, uint lane, uint sg,
                         threadgroup float *reduction) {
  const ulong start = ulong(row) * p.width;
  float squares = 0.0f;
  for (uint i = tid; i < p.width; i += HY4_REDUCE_THREADS) {
    const float x = float(branch[start + i]);
    squares = fma(x, x, squares);
  }
  const float inverse = rsqrt(reduce_sum(squares, reduction, lane, sg) / float(p.width) + p.epsilon);
  for (uint i = tid; i < p.width; i += HY4_REDUCE_THREADS)
    output[start + i] = float(residual[start + i]) + (float(branch[start + i]) * inverse) * norm[i];
}

#define MTP_RESIDUAL(NAME, TYPE)                                                                                        \
  kernel void NAME(device const bfloat *branch [[buffer(0)]], device const float *norm [[buffer(1)]],                   \
                   device const TYPE *residual [[buffer(2)]], device float *output [[buffer(3)]],                      \
                   constant RuntimeRmsParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],             \
                   uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                 \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                                       \
    threadgroup float reduction[HY4_REDUCE_THREADS / 32];                                                               \
    mtp_residual(branch, norm, residual, output, p, row, tid, lane, sg, reduction);                                    \
  }
MTP_RESIDUAL(hy4_mtp_residual, float)
MTP_RESIDUAL(hy4_mtp_residual_bf16, bfloat)
#undef MTP_RESIDUAL

inline float activation(device const uchar *buffer, bool bf16, ulong index) {
  return bf16 ? float(reinterpret_cast<device const bfloat *>(buffer)[index])
              : reinterpret_cast<device const float *>(buffer)[index];
}

inline void rotate_pair(float even, float odd, device bfloat *output, uint pair, uint position, float theta) {
  const float angle = float(position) * powr(theta, -float(pair) / float(HY4_ROPE_WIDTH / 2));
  const float c = precise::cos(angle), s = precise::sin(angle);
  output[2 * pair] = bfloat(even * c - odd * s);
  output[2 * pair + 1] = bfloat(even * s + odd * c);
}

inline void kv_latent(device const uchar *input, device const float *norm, device bfloat *output,
                      device const uint *positions, constant Hy4RopeParams &p, uint row, uint tid, uint lane, uint sg,
                      threadgroup float *reduction) {
  const ulong start = ulong(row) * HY4_KEY_WIDTH;
  output += start;
  float squares = 0.0f;
  for (uint i = tid; i < HY4_LATENT_WIDTH; i += HY4_REDUCE_THREADS) {
    const float x = activation(input, p.input_bf16, start + i);
    squares = fma(x, x, squares);
  }
  const float inverse = rsqrt(reduce_sum(squares, reduction, lane, sg) / float(HY4_LATENT_WIDTH) + p.epsilon);
  for (uint i = tid; i < HY4_LATENT_WIDTH; i += HY4_REDUCE_THREADS)
    output[i] = bfloat(activation(input, p.input_bf16, start + i) * inverse * norm[i]);
  if (tid < HY4_ROPE_WIDTH / 2) {
    const ulong at = start + HY4_LATENT_WIDTH + 2 * tid;
    rotate_pair(activation(input, p.input_bf16, at), activation(input, p.input_bf16, at + 1),
                output + HY4_LATENT_WIDTH, tid, p.use_positions ? positions[row] : p.first_position + row, p.theta);
  }
}

kernel void hy4_kv_latent(device const uchar *input [[buffer(0)]], device const float *norm [[buffer(1)]],
                          device bfloat *output [[buffer(2)]], device const uint *positions [[buffer(3)]],
                          constant Hy4RopeParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reduction[HY4_REDUCE_THREADS / 32];
  kv_latent(input, norm, output, positions, p, row, tid, lane, sg, reduction);
}

// runtime_rms_bf16_to_bf16 of the query's rank rows (group y 0) and
// hy4_kv_latent of the KV rows (group y 1) in one dispatch, grid (rows, 2):
// each threadgroup runs its kernel's body, bit for bit.
kernel void hy4_q_norm_kv_latent(device const bfloat *query [[buffer(0)]], device const float *query_norm [[buffer(1)]],
                                 device bfloat *query_out [[buffer(2)]], device const uchar *kv [[buffer(3)]],
                                 device const float *kv_norm [[buffer(4)]], device bfloat *latents [[buffer(5)]],
                                 device const uint *positions [[buffer(6)]],
                                 constant Hy4QueryNormKvParams &p [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reduction[HY4_REDUCE_THREADS / 32];
  if (group.y == 0)
    runtime_rms(query, query_norm, query_out, p.query, group.x, tid, lane, sg, reduction);
  else
    kv_latent(kv, kv_norm, latents, positions, p.kv, group.x, tid, lane, sg, reduction);
}

kernel void hy4_query_rope(device const uchar *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
                           device const uint *positions [[buffer(2)]], constant Hy4RopeParams &p [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]], uint pair [[thread_index_in_threadgroup]]) {
  const ulong vector = ulong(group.x) * p.heads + group.y;
  const ulong at = (vector + 1) * p.input_width - HY4_ROPE_WIDTH + 2 * pair;
  rotate_pair(activation(input, p.input_bf16, at), activation(input, p.input_bf16, at + 1),
              output + vector * HY4_KEY_WIDTH + HY4_LATENT_WIDTH, pair,
              p.use_positions ? positions[group.x] : p.first_position + group.x, p.theta);
}

// One SIMD group per output column. Group z selects a head and group y
// an activation row, including a verify row of any lane in the batch.
template <class Out, bool Gate>
inline void head_dot(device const uchar *input, device const bfloat *weight, device Out *out, device const uchar *gate,
                     constant Hy4PerHeadParams &p, uint3 group, uint lane, uint sg) {
  const uint column = 4 * group.x + sg, head = group.z;
  if (column >= p.output_width) return;
  const ulong row_head = ulong(group.y) * p.heads + head;
  weight += (ulong(head) * p.output_width + column) * p.input_width;
  float sum = 0.0f;
  // The lane's products in order, up to HY4_HEAD_LOADS of each operand loaded
  // before they are added so the loads overlap.
  uint k = lane;
  for (; k + 32 * (HY4_HEAD_LOADS - 1) < p.input_width; k += 32 * HY4_HEAD_LOADS) {
    float xs[HY4_HEAD_LOADS], ws[HY4_HEAD_LOADS];
#pragma unroll
    for (uint i = 0; i < HY4_HEAD_LOADS; ++i) {
      xs[i] = float(bfloat(activation(input, p.input_bf16, row_head * p.input_stride + k + 32 * i)));
      ws[i] = float(weight[k + 32 * i]);
    }
#pragma unroll
    for (uint i = 0; i < HY4_HEAD_LOADS; ++i) sum = fma(xs[i], ws[i], sum);
  }
  for (; k < p.input_width; k += 32)
    sum = fma(float(bfloat(activation(input, p.input_bf16, row_head * p.input_stride + k))), float(weight[k]), sum);
  sum = simd_sum(sum);
  if (lane == 0) {
    const ulong at = row_head * p.output_stride + column;
    out[at] = Out(Gate ? sum * logistic(activation(gate, p.gate_bf16, at)) : sum);
  }
}

// Four SIMD groups cover 64 columns. Each group uses two accumulators
// per row tile and shares the weight fragment across the prefill row tiles.
template <class Out, bool Gate, uint RowTiles>
inline void head_mma(device const uchar *input, device const bfloat *weight, device Out *out, device const uchar *gate,
                     constant Hy4PerHeadParams &p, uint3 group, uint lane, uint sg) {
  const auto m = sgmatrix::lane_map(lane);
  const uint firstRow = group.y * RowTiles * HY4_HEAD_MMA_ROWS + m.fm, head = group.z;
  const uint col = group.x * HY4_HEAD_MMA_COLUMNS + sg * 16 + m.fn;
  const ulong head_weight = ulong(head) * p.output_width * p.input_width;
  float2 sum[RowTiles][2] = {};
  // HY4_HEAD_LOADS steps of 8 inputs at a time, their operands loaded before
  // any is multiplied so the loads overlap; the products add in step order.
  for (uint k0 = 0; k0 < p.input_width; k0 += 8 * HY4_HEAD_LOADS) {
    bfloat2 a[HY4_HEAD_LOADS][RowTiles], b[HY4_HEAD_LOADS][2];
#pragma unroll
    for (uint i = 0; i < HY4_HEAD_LOADS; ++i) {
      const uint k = k0 + 8 * i;
      for (uint tile = 0; tile < RowTiles; ++tile) {
        const uint row = firstRow + tile * HY4_HEAD_MMA_ROWS;
        a[i][tile] = bfloat2(bfloat(0.0f));
        if (row < p.rows && k < p.input_width) {
          const ulong at = (ulong(row) * p.heads + head) * p.input_stride + k + m.fn;
          a[i][tile] = bfloat2(bfloat(activation(input, p.input_bf16, at)),
                               bfloat(activation(input, p.input_bf16, at + 1)));
        }
      }
      for (uint j = 0; j < 2; ++j) {
        const uint c = col + j * 8;
        b[i][j] = bfloat2(bfloat(0.0f));
        if (c < p.output_width && k < p.input_width)
          b[i][j] = bfloat2(weight[head_weight + ulong(c) * p.input_width + k + m.fm],
                            weight[head_weight + ulong(c + 1) * p.input_width + k + m.fm]);
      }
    }
#pragma unroll
    for (uint i = 0; i < HY4_HEAD_LOADS; ++i) {
      if (k0 + 8 * i >= p.input_width) break;   // uniform per threadgroup
      for (uint j = 0; j < 2; ++j)
        for (uint tile = 0; tile < RowTiles; ++tile) sgmatrix::mma_acc<bfloat>(sum[tile][j], a[i][tile], b[i][j]);
    }
  }
  for (uint tile = 0; tile < RowTiles; ++tile) {
    const uint row = firstRow + tile * HY4_HEAD_MMA_ROWS;
    if (row >= p.rows) break;
    const ulong row_head = ulong(row) * p.heads + head;
    for (uint j = 0; j < 2; ++j) {
      const uint c = col + j * 8;
      if (c >= p.output_width) continue;
      const ulong at = row_head * p.output_stride + c;
      const float2 value = sum[tile][j];
      out[at] = Out(Gate ? value.x * logistic(activation(gate, p.gate_bf16, at)) : value.x);
      out[at + 1] = Out(Gate ? value.y * logistic(activation(gate, p.gate_bf16, at + 1)) : value.y);
    }
  }
}

#define HEAD_KERNEL(NAME, FN, OUT, ...) \
  kernel void NAME(device const uchar *input [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                   device OUT *out [[buffer(2)]], device const uchar *gate [[buffer(3)]], \
                   constant Hy4PerHeadParams &p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]], \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    FN<OUT, __VA_ARGS__>(input, weight, out, gate, p, group, lane, sg); \
  }
HEAD_KERNEL(hy4_per_head_dot_bf16, head_dot, bfloat, false)
HEAD_KERNEL(hy4_per_head_dot_f32, head_dot, float, false)
HEAD_KERNEL(hy4_per_head_dot_gate, head_dot, bfloat, true)
// hy4_per_head_dot_bf16 (k_b into the absorbed query's latent part) and
// hy4_query_rope (into its RoPE part) in one dispatch: the grid's last column
// group of each (row, head) runs the query RoPE's threadgroup, its first
// HY4_ROPE_WIDTH / 2 threads one pair each, bit for bit.
kernel void hy4_per_head_dot_bf16_rope(device const uchar *input [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                                       device bfloat *out [[buffer(2)]], device const uchar *gate [[buffer(3)]],
                                       device const uint *positions [[buffer(4)]],
                                       constant Hy4PerHeadRopeParams &params [[buffer(5)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  constant Hy4PerHeadParams &p = params.head;
  constant Hy4RopeParams &rope = params.rope;
  if (group.x < (p.output_width + 3) / 4) {
    head_dot<bfloat, false>(input, weight, out, gate, p, group, lane, sg);
    return;
  }
  if (tid >= HY4_ROPE_WIDTH / 2) return;
  const ulong vector = ulong(group.y) * rope.heads + group.z;
  const ulong at = (vector + 1) * rope.input_width - HY4_ROPE_WIDTH + 2 * tid;
  rotate_pair(activation(input, rope.input_bf16, at), activation(input, rope.input_bf16, at + 1),
              out + vector * HY4_KEY_WIDTH + HY4_LATENT_WIDTH, tid,
              rope.use_positions ? positions[group.y] : rope.first_position + group.y, rope.theta);
}
HEAD_KERNEL(hy4_per_head_mma_bf16, head_mma, bfloat, false, 1)
HEAD_KERNEL(hy4_per_head_mma_f32, head_mma, float, false, 1)
HEAD_KERNEL(hy4_per_head_mma_gate, head_mma, bfloat, true, 1)
HEAD_KERNEL(hy4_per_head_mma16_bf16, head_mma, bfloat, false, 2)
HEAD_KERNEL(hy4_per_head_mma16_f32, head_mma, float, false, 2)
HEAD_KERNEL(hy4_per_head_mma16_gate, head_mma, bfloat, true, 2)
#undef HEAD_KERNEL
