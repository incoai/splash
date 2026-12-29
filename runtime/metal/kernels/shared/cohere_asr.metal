// Cohere Transcribe 2's encoder/decoder kernels (metal/abi/CohereAsr.h,
// model/CohereAsr.mm): row and per-head RMS norms with optional RoPE, SwiGLU
// and GLU products, scaled residual adds, the subsampler's 2-D and depthwise
// convolutions, the conformer depthwise convolution with batch norm, and the
// decoder's grouped-query causal and cross attention.

#include "metal/abi/CohereAsr.h"
#include "metal/kernels/common/activation.h"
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


// ---------------------------------------------------------------------------
// Alignment heads (Cohere Transcribe 2 word timestamps / forced alignment)

// A BF16-input projection by BF16 weights and bias into FP32 columns.
// Each threadgroup of 256 threads (8 warps) computes 8 output columns over
// 8 input rows: warp w owns column group.x * 8 + w, whose dot products with
// the 8 rows are reduced across the warp's 32 lanes (coalesced reads of both
// the weights and the input rows).
kernel void asr_linear_bf16_f32(device const bfloat *input [[buffer(0)]],
                                device const bfloat *weight [[buffer(1)]],
                                device const bfloat *bias [[buffer(2)]],
                                device float *output [[buffer(3)]],
                                constant AsrLinearF32Params &params [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint warp [[simdgroup_index_in_threadgroup]]) {
  const uint inputSize = params.inputSize;
  const uint outputSize = params.outputSize;
  const uint column = group.x * 8 + warp;
  if (column >= outputSize) return;
  const uint rowBase = group.y * 8;
  const uint rows = params.rows;
  const bool m0 = rowBase + 0 < rows, m1 = rowBase + 1 < rows;
  const bool m2 = rowBase + 2 < rows, m3 = rowBase + 3 < rows;
  const bool m4 = rowBase + 4 < rows, m5 = rowBase + 5 < rows;
  const bool m6 = rowBase + 6 < rows, m7 = rowBase + 7 < rows;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  device const bfloat *w = weight + ulong(column) * inputSize;
  device const bfloat *x0 = input + ulong(rowBase + 0) * inputSize;
  device const bfloat *x1 = input + ulong(rowBase + 1) * inputSize;
  device const bfloat *x2 = input + ulong(rowBase + 2) * inputSize;
  device const bfloat *x3 = input + ulong(rowBase + 3) * inputSize;
  device const bfloat *x4 = input + ulong(rowBase + 4) * inputSize;
  device const bfloat *x5 = input + ulong(rowBase + 5) * inputSize;
  device const bfloat *x6 = input + ulong(rowBase + 6) * inputSize;
  device const bfloat *x7 = input + ulong(rowBase + 7) * inputSize;
  for (uint k = lane; k < inputSize; k += 32) {
    const float wv = float(w[k]);
    if (m0) a0 += float(x0[k]) * wv;
    if (m1) a1 += float(x1[k]) * wv;
    if (m2) a2 += float(x2[k]) * wv;
    if (m3) a3 += float(x3[k]) * wv;
    if (m4) a4 += float(x4[k]) * wv;
    if (m5) a5 += float(x5[k]) * wv;
    if (m6) a6 += float(x6[k]) * wv;
    if (m7) a7 += float(x7[k]) * wv;
  }
  a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
  a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
  if (lane != 0) return;
  const float b = float(bias[column]);
  if (m0) output[ulong(rowBase + 0) * outputSize + column] = a0 + b;
  if (m1) output[ulong(rowBase + 1) * outputSize + column] = a1 + b;
  if (m2) output[ulong(rowBase + 2) * outputSize + column] = a2 + b;
  if (m3) output[ulong(rowBase + 3) * outputSize + column] = a3 + b;
  if (m4) output[ulong(rowBase + 4) * outputSize + column] = a4 + b;
  if (m5) output[ulong(rowBase + 5) * outputSize + column] = a5 + b;
  if (m6) output[ulong(rowBase + 6) * outputSize + column] = a6 + b;
  if (m7) output[ulong(rowBase + 7) * outputSize + column] = a7 + b;
}

// In-place log-softmax of each row of `classes` floats.
kernel void asr_log_softmax_f32(device float *values [[buffer(0)]],
                                constant AsrLogSoftmaxParams &params [[buffer(1)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  const uint classes = params.classes;
  device float *rowValues = values + ulong(row) * classes;
  threadgroup float partials[8];
  float localMax = -INFINITY;
  for (uint c = tid; c < classes; c += 256) localMax = max(localMax, rowValues[c]);
  localMax = simd_max(localMax);
  if (lane == 0) partials[simdgroup] = localMax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rowMax = partials[0];
  for (uint i = 1; i < 8; ++i) rowMax = max(rowMax, partials[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float localSum = 0.0f;
  for (uint c = tid; c < classes; c += 256) localSum += exp(rowValues[c] - rowMax);
  localSum = simd_sum(localSum);
  if (lane == 0) partials[simdgroup] = localSum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rowSum = 0.0f;
  for (uint i = 0; i < 8; ++i) rowSum += partials[i];
  const float offset = rowMax + log(max(rowSum, 1e-30f));
  for (uint c = tid; c < classes; c += 256) rowValues[c] -= offset;
}

// The alignment projector's mel convolution: BF16 log-mel frames convolved
// with BF16 weights into FP32 rows of `outChannels` (SAME padding).
kernel void asr_mel_projection(device const bfloat *input [[buffer(0)]],
                               device const bfloat *weight [[buffer(1)]],
                               device const bfloat *bias [[buffer(2)]],
                               device float *output [[buffer(3)]],
                               constant AsrMelProjectionParams &params [[buffer(4)]],
                               uint time [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  const uint inChannels = params.inChannels;
  const uint outChannels = params.outChannels;
  const uint kernelSize = params.kernelSize;
  const int pad = int(kernelSize / 2);
  for (uint oc = tid; oc < outChannels; oc += 256) {
    float sum = float(bias[oc]);
    for (uint k = 0; k < kernelSize; ++k) {
      const int sourceTime = int(time) + int(k) - pad;
      if (sourceTime < 0 || sourceTime >= int(params.frames)) continue;
      device const bfloat *frame = input + ulong(sourceTime) * inChannels;
      for (uint ic = 0; ic < inChannels; ++ic)
        sum += float(frame[ic]) * float(weight[(ulong(oc) * inChannels + ic) * kernelSize + k]);
    }
    output[ulong(time) * outChannels + oc] = sum;
  }
}

// encProjection[t / subframes][c] + subframeEmbeddings[t % subframes][c] +
// melProjection[t][c].
kernel void asr_boundary_project(device const float *encoderProjection [[buffer(0)]],
                                 device const bfloat *subframeEmbeddings [[buffer(1)]],
                                 device const float *melProjection [[buffer(2)]],
                                 device float *output [[buffer(3)]],
                                 constant AsrBoundaryProjectParams &params [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
  const uint total = params.frames * params.hidden;
  if (gid >= total) return;
  const uint t = gid / params.hidden;
  const uint c = gid % params.hidden;
  const float enc = encoderProjection[(ulong(t / params.subframes)) * params.hidden + c];
  const float sub = float(subframeEmbeddings[(ulong(t % params.subframes)) * params.hidden + c]);
  output[gid] = enc + sub + melProjection[gid];
}

// GroupNorm(1, channels) over one sample's time x channels values: mean and
// reciprocal standard deviation into stats[0] and stats[1].
kernel void asr_groupnorm_stats(device const float *values [[buffer(0)]],
                                device float *stats [[buffer(1)]],
                                constant AsrGroupNormParams &params [[buffer(2)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  float sum = 0.0f, squares = 0.0f;
  for (uint i = tid; i < params.count; i += 256) {
    const float value = values[i];
    sum += value;
    squares += value * value;
  }
  sum = simd_sum(sum);
  squares = simd_sum(squares);
  threadgroup float sums[8];
  threadgroup float squaresPartials[8];
  if (lane == 0) {
    sums[simdgroup] = sum;
    squaresPartials[simdgroup] = squares;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f, totalSquares = 0.0f;
  for (uint i = 0; i < 8; ++i) {
    total += sums[i];
    totalSquares += squaresPartials[i];
  }
  const float count = float(params.count);
  const float mean = total / count;
  float variance = totalSquares / count - mean * mean;
  if (variance < 0.0f) variance = 0.0f;
  stats[0] = mean;
  stats[1] = rsqrt(variance + params.epsilon);
}

kernel void asr_groupnorm_apply(device const float *input [[buffer(0)]],
                                device const bfloat *weight [[buffer(1)]],
                                device const bfloat *bias [[buffer(2)]],
                                device const float *stats [[buffer(3)]],
                                device float *output [[buffer(4)]],
                                constant AsrGroupNormParams &params [[buffer(5)]],
                                uint gid [[thread_position_in_grid]]) {
  if (gid >= params.count) return;
  const uint c = gid % params.channels;
  output[gid] = (input[gid] - stats[0]) * stats[1] * float(weight[c]) + float(bias[c]);
}

// Dilated 1-D convolution of float rows with BF16 weights (SAME padding).
kernel void asr_dilated_conv1d(device const float *input [[buffer(0)]],
                               device const bfloat *weight [[buffer(1)]],
                               device const bfloat *bias [[buffer(2)]],
                               device float *output [[buffer(3)]],
                               constant AsrDilatedConvParams &params [[buffer(4)]],
                               uint time [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  const uint channels = params.channels;
  const uint kernelSize = params.kernelSize;
  const int pad = int(kernelSize / 2) * int(params.dilation);
  for (uint oc = tid; oc < channels; oc += 256) {
    float sum = float(bias[oc]);
    for (uint k = 0; k < kernelSize; ++k) {
      const int sourceTime = int(time) + int(k) * int(params.dilation) - pad;
      if (sourceTime < 0 || sourceTime >= int(params.time)) continue;
      device const float *row = input + ulong(sourceTime) * channels;
      device const bfloat *w = weight + (ulong(oc) * channels) * kernelSize + k;
      for (uint ic = 0; ic < channels; ++ic)
        sum += row[ic] * float(w[ulong(ic) * kernelSize]);
    }
    output[ulong(time) * channels + oc] = sum;
  }
}

kernel void asr_gelu_f32_inplace(device float *values [[buffer(0)]],
                                 constant AsrElementwiseParams &params [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
  if (gid >= params.count) return;
  values[gid] = splash_gelu_erf(values[gid]);
}

kernel void asr_pointwise_f32(device const float *input [[buffer(0)]],
                              device const bfloat *weight [[buffer(1)]],
                              device const bfloat *bias [[buffer(2)]],
                              device float *output [[buffer(3)]],
                              constant AsrPointwiseParams &params [[buffer(4)]],
                              uint time [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  const uint inChannels = params.inChannels;
  const uint outChannels = params.outChannels;
  device const float *row = input + ulong(time) * inChannels;
  for (uint oc = tid; oc < outChannels; oc += 256) {
    float sum = float(bias[oc]);
    device const bfloat *w = weight + ulong(oc) * inChannels;
    for (uint ic = 0; ic < inChannels; ++ic) sum += row[ic] * float(w[ic]);
    output[ulong(time) * outChannels + oc] = sum;
  }
}

kernel void asr_add_f32_inplace(device float *residual [[buffer(0)]],
                                device const float *delta [[buffer(1)]],
                                constant AsrElementwiseParams &params [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
  if (gid >= params.count) return;
  residual[gid] += delta[gid];
}

kernel void asr_copy_bf16(device const bfloat *input [[buffer(0)]],
                          device bfloat *output [[buffer(1)]],
                          constant AsrElementwiseParams &params [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
  if (gid >= params.count) return;
  output[gid] = input[gid];
}
