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

void addCopyBf16(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                 const metal::MetalBuffer &output, uint32_t count) {
  graph.add("asr_copy_bf16", {input, output},
            AsrElementwiseParams{count, 1.0F}, {gridFor(count, 256), 1, 1},
            {256, 1, 1});
}

void addLinearBf16ToF32(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                        const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                        const metal::MetalBuffer &output, uint32_t rows,
                        uint32_t inputSize, uint32_t outputSize) {
  const AsrLinearF32Params params{rows, inputSize, outputSize};
  graph.add("asr_linear_bf16_f32", {input, weight, bias, output}, params,
            {(outputSize + 7) / 8, (rows + 7) / 8, 1}, {256, 1, 1});
}

void addLogSoftmax(metal::CommandGraph &graph, const metal::MetalBuffer &values,
                   uint32_t rows, uint32_t classes) {
  graph.add("asr_log_softmax_f32", {values}, AsrLogSoftmaxParams{classes},
            {rows, 1, 1}, {256, 1, 1});
}

void addMelProjection(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                      const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                      const metal::MetalBuffer &output, uint32_t frames,
                      uint32_t inChannels, uint32_t outChannels, uint32_t kernelSize) {
  const AsrMelProjectionParams params{frames, inChannels, outChannels, kernelSize};
  graph.add("asr_mel_projection", {input, weight, bias, output}, params,
            {frames, 1, 1}, {256, 1, 1});
}

void addBoundaryProject(metal::CommandGraph &graph,
                        const metal::MetalBuffer &encoderProjection,
                        const metal::MetalBuffer &subframeEmbeddings,
                        const metal::MetalBuffer &melProjection,
                        const metal::MetalBuffer &output, uint32_t frames,
                        uint32_t hidden, uint32_t subframes) {
  const AsrBoundaryProjectParams params{frames, hidden, subframes};
  graph.add("asr_boundary_project",
            {encoderProjection, subframeEmbeddings, melProjection, output}, params,
            {gridFor(uint64_t(frames) * hidden, 256), 1, 1}, {256, 1, 1});
}

void addGroupNormStats(metal::CommandGraph &graph, const metal::MetalBuffer &values,
                       const metal::MetalBuffer &stats, uint32_t count,
                       uint32_t channels, float epsilon) {
  const AsrGroupNormParams params{count, channels, epsilon};
  graph.add("asr_groupnorm_stats", {values, stats}, params, {1, 1, 1}, {256, 1, 1});
}

void addGroupNormApply(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                       const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                       const metal::MetalBuffer &stats, const metal::MetalBuffer &output,
                       uint32_t count, uint32_t channels, float epsilon) {
  const AsrGroupNormParams params{count, channels, epsilon};
  graph.add("asr_groupnorm_apply", {input, weight, bias, stats, output}, params,
            {gridFor(count, 256), 1, 1}, {256, 1, 1});
}

void addDilatedConv1d(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                      const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                      const metal::MetalBuffer &output, uint32_t time,
                      uint32_t channels, uint32_t kernelSize, uint32_t dilation) {
  const AsrDilatedConvParams params{time, channels, kernelSize, dilation};
  graph.add("asr_dilated_conv1d", {input, weight, bias, output}, params,
            {time, 1, 1}, {256, 1, 1});
}

void addGeluInplace(metal::CommandGraph &graph, const metal::MetalBuffer &values,
                    uint32_t count) {
  graph.add("asr_gelu_f32_inplace", {values}, AsrElementwiseParams{count, 1.0F},
            {gridFor(count, 256), 1, 1}, {256, 1, 1});
}

void addPointwise(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                  const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                  const metal::MetalBuffer &output, uint32_t time,
                  uint32_t inChannels, uint32_t outChannels) {
  const AsrPointwiseParams params{time, inChannels, outChannels};
  graph.add("asr_pointwise_f32", {input, weight, bias, output}, params,
            {time, 1, 1}, {256, 1, 1});
}

void addAddF32Inplace(metal::CommandGraph &graph, const metal::MetalBuffer &residual,
                      const metal::MetalBuffer &delta, uint32_t count) {
  graph.add("asr_add_f32_inplace", {residual, delta},
            AsrElementwiseParams{count, 1.0F}, {gridFor(count, 256), 1, 1},
            {256, 1, 1});
}

} // namespace splash::ops::asr
