#pragma once

// Parameter layouts of the Cohere Transcribe 2 kernels
// (kernels/shared/cohere_asr.metal) and their host dispatch
// (model/CohereAsr.mm). The encoder is a FastConformer with per-head QK
// RMSNorm and RoPE; the decoder is a Transformer with grouped-query causal
// self-attention and full cross-attention over the encoder's projected rows.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Rows of `width` bf16 values normalized over their fp32 RMS plus `epsilon`.
struct AsrRmsNormParams {
  uint32_t width;
  float epsilon;
};

static_assert(sizeof(AsrRmsNormParams) == 8,
              "ASR RMS norm parameters are 8 bytes on both sides");

// One threadgroup per (row, head) of a head-major tensor whose heads lie
// back to back in every row: row r, head h at (r * heads + h) * headDim.
// `positionOffset` is added to the row for RoPE.
struct AsrHeadNormParams {
  uint32_t heads;
  uint32_t headDim;
  uint32_t positionOffset;
  float epsilon;
};

static_assert(sizeof(AsrHeadNormParams) == 16,
              "ASR head norm parameters are 16 bytes on both sides");

// One thread per element of a 1-D tensor.
struct AsrElementwiseParams {
  uint32_t count;
  float scale;
};

static_assert(sizeof(AsrElementwiseParams) == 8,
              "ASR elementwise parameters are 8 bytes on both sides");

// One row per threadgroup: the row's two halves of `width` values, each
// multiplied into the first as GLU does.
struct AsrGluParams {
  uint32_t width;
  uint32_t rows;
};

static_assert(sizeof(AsrGluParams) == 8,
              "ASR GLU parameters are 8 bytes on both sides");

// Depthwise 1-D convolution over time (rows) with a per-channel kernel,
// then batch normalization and SiLU, as the conformer convolution module.
struct AsrConvolutionParams {
  uint32_t time;
  uint32_t channels;
  uint32_t kernelSize;
  float batchNormEpsilon;
};

static_assert(sizeof(AsrConvolutionParams) == 16,
              "ASR convolution parameters are 16 bytes on both sides");

// A 2-D convolution over [height][width][channels] tensors, the checkpoint's
// weights [outChannels][inChannels / groups][kernelHeight][kernelWidth].
struct AsrConv2dParams {
  uint32_t inHeight, inWidth;
  uint32_t outHeight, outWidth;
  uint32_t inChannels, outChannels;
  uint32_t kernelHeight, kernelWidth;
  uint32_t stride, padding;
  uint32_t groups, activation;
  uint32_t total;
};

static_assert(sizeof(AsrConv2dParams) == 52,
              "ASR conv2d parameters are 52 bytes on both sides");

// Flattens the subsampler's [height][width][channels] output into the
// [height][channels * width] rows its projection reads, channels first.
struct AsrCollateParams {
  uint32_t height, width, channels;
};

static_assert(sizeof(AsrCollateParams) == 12,
              "ASR collate parameters are 12 bytes on both sides");

// Embedding table rows gathered by token id.
struct AsrEmbedParams {
  uint32_t rows, hidden;
};

static_assert(sizeof(AsrEmbedParams) == 8,
              "ASR embedding parameters are 8 bytes on both sides");

// Attention over queries [queryRows][heads][headDim] (rowMajor) against keys
// and values laid out [keyRows][keyValueHeads * headDim], with optional
// grouped-query heads and a causal mask over global query positions
// [queryStartPosition, queryStartPosition + queryRows).
struct AsrAttentionParams {
  uint32_t queryRows, keyRows;
  uint32_t heads, keyValueHeads;
  uint32_t headDim;
  uint32_t queryRowStride, queryHeadStride;
  uint32_t keyRowStride, valueRowStride;
  uint32_t outputRowStride;
  uint32_t queryStartPosition, causal;
  float scale;
  uint32_t padding;
};

static_assert(sizeof(AsrAttentionParams) == 56,
              "ASR attention parameters are 56 bytes on both sides");

// A BF16-input projection with BF16 weights and bias, writing FP32 rows:
// output[r][n] = bias[n] + sum_k input[r][k] * weight[n][k], for the CTC and
// encoder-projection heads of the alignment modules.
struct AsrLinearF32Params {
  uint32_t rows, inputSize, outputSize;
};

static_assert(sizeof(AsrLinearF32Params) == 12,
              "ASR linear parameters are 12 bytes on both sides");

struct AsrLogSoftmaxParams {
  uint32_t classes;
};

static_assert(sizeof(AsrLogSoftmaxParams) == 4,
              "ASR log-softmax parameters are 4 bytes");

// The alignment head's mel projection: a 1-D convolution of the BF16 log-mel
// frames (inChannels = 128) to BF16 weights into a float result.
struct AsrMelProjectionParams {
  uint32_t frames, inChannels, outChannels, kernelSize;
};

static_assert(sizeof(AsrMelProjectionParams) == 16,
              "ASR mel projection parameters are 16 bytes on both sides");

// encProjection[r][c] + subframeEmbeddings[r % subframes][c] + mel[c][r],
// for every spectrogram frame r.
struct AsrBoundaryProjectParams {
  uint32_t frames, hidden, subframes;
};

static_assert(sizeof(AsrBoundaryProjectParams) == 12,
              "ASR boundary projector parameters are 12 bytes on both sides");

struct AsrGroupNormParams {
  uint32_t count, channels;
  float epsilon;
};

static_assert(sizeof(AsrGroupNormParams) == 12,
              "ASR group-norm parameters are 12 bytes on both sides");

// A 1-D convolution over float rows of `channels` values, BF16 weight
// [channels][channels][kernelSize], dilation as given (SAME padding).
struct AsrDilatedConvParams {
  uint32_t time, channels, kernelSize, dilation;
};

static_assert(sizeof(AsrDilatedConvParams) == 16,
              "ASR convolution parameters are 16 bytes on both sides");

// A pointwise convolution over float rows, BF16 weight [outChannels][inChannels].
struct AsrPointwiseParams {
  uint32_t time, inChannels, outChannels;
};

static_assert(sizeof(AsrPointwiseParams) == 12,
              "ASR pointwise parameters are 12 bytes on both sides");
