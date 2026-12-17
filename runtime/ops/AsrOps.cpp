#include "ops/AsrOps.hpp"

#include <cstddef>

namespace splash::ops::asr {
namespace {

size_t gridFor(uint64_t count, uint64_t threads) noexcept {
  return size_t((count + threads - 1) / threads);
}

} // namespace

void addRmsNorm(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                const metal::MetalBuffer &weight, const metal::MetalBuffer &output,
                uint32_t rows, uint32_t width, float epsilon) {
  graph.add("asr_rmsnorm_rows", {input, weight, output},
            AsrRmsNormParams{width, epsilon}, {rows, 1, 1}, {256, 1, 1});
}

void addHeadNorm(metal::CommandGraph &graph, const metal::MetalBuffer &x,
                 const metal::MetalBuffer &weight, uint32_t rows, uint32_t heads,
                 uint32_t headDim, uint32_t positionOffset, float epsilon,
                 const metal::MetalBuffer *frequencies) {
  const AsrHeadNormParams params{heads, headDim, positionOffset, epsilon};
  if (frequencies)
    graph.add("asr_head_norm_rope", {x, weight, *frequencies}, params,
              {uint64_t(rows) * heads, 1, 1}, {256, 1, 1});
  else
    graph.add("asr_head_norm", {x, weight}, params,
              {uint64_t(rows) * heads, 1, 1}, {256, 1, 1});
}

void addAddScaled(metal::CommandGraph &graph, const metal::MetalBuffer &residual,
                  const metal::MetalBuffer &delta, uint32_t count, float scale) {
  graph.add("asr_add_scaled", {residual, delta},
            AsrElementwiseParams{count, scale}, {gridFor(count, 256), 1, 1},
            {256, 1, 1});
}

void addSwiglu(metal::CommandGraph &graph, const metal::MetalBuffer &gate,
               const metal::MetalBuffer &up, const metal::MetalBuffer &output,
               uint32_t count) {
  graph.add("asr_swiglu", {gate, up, output},
            AsrElementwiseParams{count, 1.0F}, {gridFor(count, 256), 1, 1},
            {256, 1, 1});
}

void addGlu(metal::CommandGraph &graph, const metal::MetalBuffer &input,
            const metal::MetalBuffer &output, uint32_t rows, uint32_t width) {
  graph.add("asr_glu", {input, output}, AsrGluParams{width, rows},
            {rows, 1, 1}, {256, 1, 1});
}

void addDepthwiseConv(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                      const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                      const metal::MetalBuffer &bnWeight,
                      const metal::MetalBuffer &bnBias,
                      const metal::MetalBuffer &bnMean,
                      const metal::MetalBuffer &bnVariance,
                      const metal::MetalBuffer &output, uint32_t time,
                      uint32_t channels, uint32_t kernelSize,
                      float batchNormEpsilon) {
  const AsrConvolutionParams params{time, channels, kernelSize, batchNormEpsilon};
  graph.add("asr_depthwise_conv_bn_silu",
            {input, weight, bias, bnWeight, bnBias, bnMean, bnVariance, output},
            params, {gridFor(uint64_t(time) * channels, 256), 1, 1}, {256, 1, 1});
}

void addConv2d(metal::CommandGraph &graph, const metal::MetalBuffer &input,
               const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
               const metal::MetalBuffer &output, uint32_t inHeight,
               uint32_t inWidth, uint32_t outHeight, uint32_t outWidth,
               uint32_t inChannels, uint32_t outChannels, uint32_t kernelHeight,
               uint32_t kernelWidth, uint32_t stride, uint32_t padding,
               uint32_t groups, bool activation) {
  const uint32_t total = outHeight * outWidth * outChannels;
  const AsrConv2dParams params{inHeight, inWidth, outHeight, outWidth,
                               inChannels, outChannels, kernelHeight, kernelWidth,
                               stride, padding, groups, activation ? 1U : 0U, total};
  graph.add("asr_conv2d", {input, weight, bias, output}, params,
            {gridFor(total, 256), 1, 1}, {256, 1, 1});
}

void addCollate(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                const metal::MetalBuffer &output, uint32_t height, uint32_t width,
                uint32_t channels) {
  graph.add("asr_collate", {input, output},
            AsrCollateParams{height, width, channels},
            {gridFor(uint64_t(height) * channels * width, 256), 1, 1}, {256, 1, 1});
}

void addEmbed(metal::CommandGraph &graph, const metal::MetalBuffer &table,
              const metal::MetalBuffer &tokens, const metal::MetalBuffer &output,
              uint32_t rows, uint32_t hidden) {
  graph.add("asr_embed", {table, tokens, output}, AsrEmbedParams{rows, hidden},
            {rows, 1, 1}, {256, 1, 1});
}

void addAttention(metal::CommandGraph &graph, const metal::MetalBuffer &queries,
                  const metal::MetalBuffer &keys, const metal::MetalBuffer &values,
                  const metal::MetalBuffer &output, uint32_t queryRows,
                  uint32_t keyRows, uint32_t heads, uint32_t keyValueHeads,
                  uint32_t headDim, uint32_t queryRowStride, uint32_t queryHeadStride,
                  uint32_t keyRowStride, uint32_t valueRowStride,
                  uint32_t outputRowStride, uint32_t queryStartPosition,
                  bool causal, float scale) {
  const AsrAttentionParams params{
      queryRows, keyRows, heads, keyValueHeads, headDim, queryRowStride,
      queryHeadStride, keyRowStride, valueRowStride, outputRowStride,
      queryStartPosition, causal ? 1U : 0U, scale, 0};
  graph.add("asr_attention", {queries, keys, values, output}, params,
            {queryRows, heads, 1}, {128, 1, 1});
}

} // namespace splash::ops::asr
