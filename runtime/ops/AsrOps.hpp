#pragma once

// Operators of Cohere Transcribe 2 (kernels/shared/cohere_asr.metal): the
// encoder's row and per-head RMS norms with RoPE, its elementwise products
// and residual updates, the subsampler's 2-D convolutions, the conformer
// depthwise convolution with batch norm, and the decoder's grouped-query or
// cross attention. The model (model/CohereAsr.mm) composes these dispatches
// with the dense projections and blocks; it names no pipeline itself.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/CohereAsr.h"

#include <cstdint>

namespace splash::ops::asr {

void addRmsNorm(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                const metal::MetalBuffer &weight, const metal::MetalBuffer &output,
                uint32_t rows, uint32_t width, float epsilon);

void addHeadNorm(metal::CommandGraph &graph, const metal::MetalBuffer &x,
                 const metal::MetalBuffer &weight, uint32_t rows, uint32_t heads,
                 uint32_t headDim, uint32_t positionOffset, float epsilon,
                 const metal::MetalBuffer *frequencies = nullptr);

void addAddScaled(metal::CommandGraph &graph, const metal::MetalBuffer &residual,
                  const metal::MetalBuffer &delta, uint32_t count, float scale);

void addSwiglu(metal::CommandGraph &graph, const metal::MetalBuffer &gate,
               const metal::MetalBuffer &up, const metal::MetalBuffer &output,
               uint32_t count);

void addGlu(metal::CommandGraph &graph, const metal::MetalBuffer &input,
            const metal::MetalBuffer &output, uint32_t rows, uint32_t width);

void addDepthwiseConv(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                      const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                      const metal::MetalBuffer &bnWeight,
                      const metal::MetalBuffer &bnBias,
                      const metal::MetalBuffer &bnMean,
                      const metal::MetalBuffer &bnVariance,
                      const metal::MetalBuffer &output, uint32_t time,
                      uint32_t channels, uint32_t kernelSize,
                      float batchNormEpsilon);

void addConv2d(metal::CommandGraph &graph, const metal::MetalBuffer &input,
               const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
               const metal::MetalBuffer &output, uint32_t inHeight,
               uint32_t inWidth, uint32_t outHeight, uint32_t outWidth,
               uint32_t inChannels, uint32_t outChannels, uint32_t kernelHeight,
               uint32_t kernelWidth, uint32_t stride, uint32_t padding,
               uint32_t groups, bool activation);

void addCollate(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                const metal::MetalBuffer &output, uint32_t height, uint32_t width,
                uint32_t channels);

void addEmbed(metal::CommandGraph &graph, const metal::MetalBuffer &table,
              const metal::MetalBuffer &tokens, const metal::MetalBuffer &output,
              uint32_t rows, uint32_t hidden);

void addAttention(metal::CommandGraph &graph, const metal::MetalBuffer &queries,
                  const metal::MetalBuffer &keys, const metal::MetalBuffer &values,
                  const metal::MetalBuffer &output, uint32_t queryRows,
                  uint32_t keyRows, uint32_t heads, uint32_t keyValueHeads,
                  uint32_t headDim, uint32_t queryRowStride, uint32_t queryHeadStride,
                  uint32_t keyRowStride, uint32_t valueRowStride,
                  uint32_t outputRowStride, uint32_t queryStartPosition,
                  bool causal, float scale);

void addCopyBf16(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                 const metal::MetalBuffer &output, uint32_t count);

void addLinearBf16ToF32(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                        const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                        const metal::MetalBuffer &output, uint32_t rows,
                        uint32_t inputSize, uint32_t outputSize);

void addLogSoftmax(metal::CommandGraph &graph, const metal::MetalBuffer &values,
                   uint32_t rows, uint32_t classes);

void addMelProjection(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                      const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                      const metal::MetalBuffer &output, uint32_t frames,
                      uint32_t inChannels, uint32_t outChannels, uint32_t kernelSize);

void addBoundaryProject(metal::CommandGraph &graph,
                        const metal::MetalBuffer &encoderProjection,
                        const metal::MetalBuffer &subframeEmbeddings,
                        const metal::MetalBuffer &melProjection,
                        const metal::MetalBuffer &output, uint32_t frames,
                        uint32_t hidden, uint32_t subframes);

void addGroupNormStats(metal::CommandGraph &graph, const metal::MetalBuffer &values,
                       const metal::MetalBuffer &stats, uint32_t count,
                       uint32_t channels, float epsilon);

void addGroupNormApply(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                       const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                       const metal::MetalBuffer &stats, const metal::MetalBuffer &output,
                       uint32_t count, uint32_t channels, float epsilon);

void addDilatedConv1d(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                      const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                      const metal::MetalBuffer &output, uint32_t time,
                      uint32_t channels, uint32_t kernelSize, uint32_t dilation);

void addGeluInplace(metal::CommandGraph &graph, const metal::MetalBuffer &values,
                    uint32_t count);

void addPointwise(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                  const metal::MetalBuffer &weight, const metal::MetalBuffer &bias,
                  const metal::MetalBuffer &output, uint32_t time,
                  uint32_t inChannels, uint32_t outChannels);

void addAddF32Inplace(metal::CommandGraph &graph, const metal::MetalBuffer &residual,
                      const metal::MetalBuffer &delta, uint32_t count);

} // namespace splash::ops::asr
