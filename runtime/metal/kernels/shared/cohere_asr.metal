// Cohere Transcribe 2's encoder/decoder kernels (metal/abi/CohereAsr.h,
// model/CohereAsr.mm): row and per-head RMS norms with optional RoPE, SwiGLU
// and GLU products, scaled residual adds, the subsampler's 2-D and depthwise
// convolutions, the conformer depthwise convolution with batch norm, and the
// decoder's grouped-query causal and cross attention.

#include "metal/abi/CohereAsr.h"
#include <metal_stdlib>

using namespace metal;

// One threadgroup of 256 threads per row; each thread accumulates its own
// columns' squares, then the threadgroup reduces them.
kernel void asr_rmsnorm_rows(device const bfloat *input [[buffer(0)]],
                             device const bfloat *weight [[buffer(1)]],
                             device bfloat *output [[buffer(2)]],
                             constant AsrRmsNormParams &params [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  const uint width = params.width;
  device const bfloat *in = input + ulong(row) * width;
  float sum = 0.0f;
  for (uint column = tid; column < width; column += 256) {
    const float value = float(in[column]);
    sum += value * value;
  }
  sum = simd_sum(sum);
  threadgroup float partials[8];
  if (lane == 0) partials[simdgroup] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < 8; ++i) total += partials[i];
  const float inverse = rsqrt(total / float(width) + params.epsilon);
  device bfloat *out = output + ulong(row) * width;
  for (uint column = tid; column < width; column += 256) {
    const bfloat normalized = bfloat(float(in[column]) * inverse);
    out[column] = bfloat(float(normalized) * float(weight[column]));
  }
}

// Per-head RMSNorm of x [rows][heads * headDim] in place, with the
// half-split RoPE applied when `frequencies` is non-null (sentinel: buffer 5
// bound to the same frequency table). Two entry points: one without RoPE
// (asr_head_norm) and one with (asr_head_norm_rope).
inline void head_norm(device bfloat *x, device const bfloat *weight,
                      constant AsrHeadNormParams &params, uint index,
                      uint tid, uint lane, uint simdgroup,
                      device const float *frequencies, bool rope,
                      threadgroup float *values, threadgroup float *partials) {
  const uint headDim = params.headDim;
  device bfloat *row = x + ulong(index) * headDim;
  float square = 0.0f;
  if (tid < headDim) {
    const float value = float(row[tid]);
    values[tid] = value;
    square = value * value;
  }
  square = simd_sum(square);
  if (lane == 0) partials[simdgroup] = square;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < 8; ++i) total += partials[i];
  const float inverse = rsqrt(total / float(headDim) + params.epsilon);
  if (tid < headDim) {
    const bfloat normalized = bfloat(values[tid] * inverse);
    const bfloat weighted = bfloat(float(normalized) * float(weight[tid]));
    values[tid] = float(weighted);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!rope) {
    if (tid < headDim)
      row[tid] = bfloat(values[tid]);
    return;
  }
  const uint halfDim = headDim / 2;
  if (tid < halfDim) {
    const uint rowIndex = index / params.heads;
    const float position = float(rowIndex + params.positionOffset);
    const float angle = position * frequencies[tid];
    const bfloat cosine = bfloat(cos(angle));
    const bfloat sine = bfloat(sin(angle));
    const float x0 = values[tid];
    const float x1 = values[tid + halfDim];
    const bfloat first = bfloat(float(bfloat(x0 * float(cosine))) -
                                float(bfloat(x1 * float(sine))));
    const bfloat second = bfloat(float(bfloat(x1 * float(cosine))) +
                                 float(bfloat(x0 * float(sine))));
    row[tid] = first;
    row[tid + halfDim] = second;
  }
}

kernel void asr_head_norm(device bfloat *x [[buffer(0)]],
                          device const bfloat *weight [[buffer(1)]],
                          constant AsrHeadNormParams &params [[buffer(2)]],
                          uint index [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[192];
  threadgroup float partials[8];
  head_norm(x, weight, params, index, tid, lane, simdgroup, nullptr, false,
            values, partials);
}

kernel void asr_head_norm_rope(device bfloat *x [[buffer(0)]],
                               device const bfloat *weight [[buffer(1)]],
                               device const float *frequencies [[buffer(2)]],
                               constant AsrHeadNormParams &params [[buffer(3)]],
                               uint index [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float values[192];
  threadgroup float partials[8];
  head_norm(x, weight, params, index, tid, lane, simdgroup, frequencies, true,
            values, partials);
}

// out[i] = bf16(silu(bf16(gate[i])) * up[i]), SwiGLU as the feed-forward
// modules compose it.
kernel void asr_swiglu(device const bfloat *gate [[buffer(0)]],
                       device const bfloat *up [[buffer(1)]],
                       device bfloat *output [[buffer(2)]],
                       constant AsrElementwiseParams &params [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  if (gid >= params.count) return;
  const float g = float(gate[gid]);
  const bfloat activated = bfloat(g / (1.0f + exp(-g)));
  output[gid] = bfloat(float(activated) * float(up[gid]));
}

// residual[i] += scale * delta[i], both bf16 in place.
kernel void asr_add_scaled(device bfloat *residual [[buffer(0)]],
                           device const bfloat *delta [[buffer(1)]],
                           constant AsrElementwiseParams &params [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
  if (gid >= params.count) return;
  residual[gid] = bfloat(float(residual[gid]) + params.scale * float(delta[gid]));
}

// GLU of a row of 2 * width values: first half times sigmoid(second half).
kernel void asr_glu(device const bfloat *input [[buffer(0)]],
                    device bfloat *output [[buffer(1)]],
                    constant AsrGluParams &params [[buffer(2)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
  const uint width = params.width;
  device const bfloat *in = input + ulong(row) * 2 * width;
  device bfloat *out = output + ulong(row) * width;
  for (uint column = tid; column < width; column += 256) {
    const float a = float(in[column]);
    const float b = float(in[width + column]);
    out[column] = bfloat(a / (1.0f + exp(-b)));
  }
}

// Depthwise convolution over time with SAME padding, then batch norm and
// SiLU. input/output are [time][channels]; weight [channels][kernel];
// per-channel bias and batch norm parameters.
kernel void asr_depthwise_conv_bn_silu(
    device const bfloat *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device const bfloat *bias [[buffer(2)]],
    device const bfloat *bn_weight [[buffer(3)]],
    device const bfloat *bn_bias [[buffer(4)]],
    device const bfloat *bn_mean [[buffer(5)]],
    device const bfloat *bn_variance [[buffer(6)]],
    device bfloat *output [[buffer(7)]],
    constant AsrConvolutionParams &params [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
  const uint time = params.time;
  const uint channels = params.channels;
  const uint total = time * channels;
  if (gid >= total) return;
  const uint t = gid / channels;
  const uint channel = gid % channels;
  const uint kernelSize = params.kernelSize;
  const int halfSize = int(kernelSize / 2);
  const ulong weightBase = ulong(channel) * kernelSize;
  float sum = float(bias[channel]);
  for (uint k = 0; k < kernelSize; ++k) {
    const int source = int(t) + int(k) - halfSize;
    if (source < 0 || source >= int(time)) continue;
    sum += float(input[ulong(source) * channels + channel]) * float(weight[weightBase + k]);
  }
  const float convOutput = float(bfloat(sum));
  const float mean = float(bn_mean[channel]);
  const float variance = float(bn_variance[channel]);
  const float normalized = (convOutput - mean) * rsqrt(variance + params.batchNormEpsilon);
  const float bnOutput = float(bfloat(normalized * float(bn_weight[channel]) +
                                     float(bn_bias[channel])));
  output[gid] = bfloat(bnOutput / (1.0f + exp(-bnOutput)));
}

// A 2-D convolution over NHWC tensors with SAME padding and an optional
// SiLU. Weights are [outChannels][inChannels / groups][kernelHeight][kernelWidth].
kernel void asr_conv2d(device const bfloat *input [[buffer(0)]],
                       device const bfloat *weight [[buffer(1)]],
                       device const bfloat *bias [[buffer(2)]],
                       device bfloat *output [[buffer(3)]],
                       constant AsrConv2dParams &params [[buffer(4)]],
                       uint gid [[thread_position_in_grid]]) {
  if (gid >= params.total) return;
  const uint outChannels = params.outChannels;
  const uint oc = gid % outChannels;
  const uint spatial = gid / outChannels;
  const uint ow = spatial % params.outWidth;
  const uint oh = spatial / params.outWidth;
  const uint inChannelsPerGroup = params.inChannels / params.groups;
  const uint outChannelsPerGroup = outChannels / params.groups;
  const uint group = oc / outChannelsPerGroup;
  const int halfH = int(params.kernelHeight / 2);
  const int halfW = int(params.kernelWidth / 2);
  const int stride = int(params.stride);
  float sum = float(bias[oc]);
  for (uint icLocal = 0; icLocal < inChannelsPerGroup; ++icLocal) {
    const uint ic = group * inChannelsPerGroup + icLocal;
    for (uint ky = 0; ky < params.kernelHeight; ++ky) {
      const int ih = int(oh) * stride - halfH + int(ky);
      if (ih < 0 || ih >= int(params.inHeight)) continue;
      for (uint kx = 0; kx < params.kernelWidth; ++kx) {
        const int iw = int(ow) * stride - halfW + int(kx);
        if (iw < 0 || iw >= int(params.inWidth)) continue;
        const ulong inIndex =
            (ulong(ih) * params.inWidth + ulong(iw)) * params.inChannels + ic;
        const ulong wIndex =
            (((ulong(oc) * inChannelsPerGroup + icLocal) * params.kernelHeight + ky) *
                 params.kernelWidth +
             kx);
        sum += float(input[inIndex]) * float(weight[wIndex]);
      }
    }
  }
  if (params.activation != 0) sum = sum / (1.0f + exp(-sum));
  output[gid] = bfloat(sum);
}

// [height][width][channels] -> [height][channels * width]
kernel void asr_collate(device const bfloat *input [[buffer(0)]],
                        device bfloat *output [[buffer(1)]],
                        constant AsrCollateParams &params [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
  const uint rowWidth = params.channels * params.width;
  const uint total = params.height * rowWidth;
  if (gid >= total) return;
  const uint row = gid / rowWidth;
  const uint column = gid % rowWidth;
  const uint channel = column / params.width;
  const uint w = column % params.width;
  output[gid] = input[(ulong(row) * params.width + w) * params.channels + channel];
}

// Embedding gather: out[r][c] = table[tokens[r]][c].
kernel void asr_embed(device const bfloat *table [[buffer(0)]],
                      device const uint *tokens [[buffer(1)]],
                      device bfloat *output [[buffer(2)]],
                      constant AsrEmbedParams &params [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
  const uint token = tokens[row];
  device const bfloat *source = table + ulong(token) * params.hidden;
  device bfloat *destination = output + ulong(row) * params.hidden;
  for (uint column = tid; column < params.hidden; column += 256)
    destination[column] = source[column];
}

// Grouped-query causal or cross attention. One threadgroup of 128 threads
// per (query row, head); each thread owns one output dimension and the keys
// it evaluates are strided across threads. headDim is 128.
kernel void asr_attention(device const bfloat *queries [[buffer(0)]],
                          device const bfloat *keys [[buffer(1)]],
                          device const bfloat *values [[buffer(2)]],
                          device bfloat *output [[buffer(3)]],
                          constant AsrAttentionParams &params [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  const uint qRow = group.x;
  const uint head = group.y;
  const uint queryRow = params.queryStartPosition + qRow;
  const uint headsPerKeyValue = params.heads / params.keyValueHeads;
  const uint keyValueHead = head / headsPerKeyValue;
  const uint keyValueOffset = keyValueHead * 128;

  threadgroup float query[128];
  threadgroup float scores[1024];
  threadgroup float partials[4];

  device const bfloat *q = queries + ulong(qRow) * params.queryRowStride +
                           ulong(head) * params.queryHeadStride;
  query[tid] = float(q[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float localMax = -INFINITY;
  for (uint k = tid; k < params.keyRows; k += 128) {
    device const bfloat *keyRow =
        keys + ulong(k) * params.keyRowStride + keyValueOffset;
    float dot = 0.0f;
    for (uint d = 0; d < 128; ++d) dot += query[d] * float(keyRow[d]);
    float score = dot * params.scale;
    if (params.causal != 0 && k > queryRow) score = -INFINITY;
    scores[k] = score;
    localMax = max(localMax, score);
  }
  localMax = simd_max(localMax);
  if (lane == 0) partials[simdgroup] = localMax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rowMax = max(max(partials[0], partials[1]), max(partials[2], partials[3]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float localSum = 0.0f;
  for (uint k = tid; k < params.keyRows; k += 128) {
    const float weight = scores[k] == -INFINITY ? 0.0f : exp(scores[k] - rowMax);
    scores[k] = weight;
    localSum += weight;
  }
  localSum = simd_sum(localSum);
  if (lane == 0) partials[simdgroup] = localSum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rowSum = partials[0] + partials[1] + partials[2] + partials[3] + 1e-20f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float accumulator = 0.0f;
  for (uint k = 0; k < params.keyRows; ++k) {
    const float weight = scores[k];
    if (weight == 0.0f) continue;
    device const bfloat *valueRow =
        values + ulong(k) * params.valueRowStride + keyValueOffset;
    accumulator += weight * float(valueRow[tid]);
  }
  device bfloat *out = output + ulong(qRow) * params.outputRowStride +
                       ulong(head) * params.queryHeadStride;
  out[tid] = bfloat(accumulator / rowSum);
}
