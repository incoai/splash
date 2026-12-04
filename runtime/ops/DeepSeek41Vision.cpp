#include "ops/DeepSeek41Vision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

constexpr uint64_t kBf16Bytes = 2;
constexpr uint64_t kFloatBytes = 4;
constexpr uint32_t kRopeDim = 32;

// 功能：按给定最大补丁数计算 DeepSeek-V4.1 视觉编码器各暂存张量字节大小。
// 参数：layout 视觉布局；maximumPatches 单图最大补丁数。
// 返回值：长度为 15 的字节数数组（对应 DeepSeek41Vision::Scratch 枚举顺序）。
std::array<uint64_t, 15> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t padded = DenseAttention::paddedKeys(maximumPatches);
  const uint64_t maxAligner = std::min<uint64_t>(maximumPatches, kDeepSeek41MaxImageTokens);
  const uint64_t alignerRows = DenseLinear::paddedRows(static_cast<uint32_t>(maxAligner));
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t headRows = uint64_t{layout.heads} * padded;
  return {
      rows * layout.paddedPatchDimension * kBf16Bytes,                // Patches
      uint64_t{maximumPatches} * kRopeDim * kFloatBytes,              // RopeCos
      uint64_t{maximumPatches} * kRopeDim * kFloatBytes,              // RopeSin
      rows * hidden * kFloatBytes,                                    // Hidden
      rows * hidden * kBf16Bytes,                                     // Normalized
      rows * (3u * hidden) * kBf16Bytes,                              // Qkv
      rows * (2u * layout.intermediateSize) * kBf16Bytes,             // GateUp
      rows * layout.intermediateSize * kBf16Bytes,                    // Intermediate
      headRows * layout.headDimension * kBf16Bytes,                   // Queries
      headRows * layout.headDimension * kBf16Bytes,                   // Keys
      headRows * layout.headDimension * kBf16Bytes,                   // Values
      rows * hidden * kBf16Bytes,                                     // Context
      alignerRows * layout.mergedHiddenSize * kBf16Bytes,             // AlignerIn
      alignerRows * layout.outputHiddenSize * kBf16Bytes,             // AlignerMid
      alignerRows * layout.outputHiddenSize * kBf16Bytes,             // AlignerOut
  };
}

// 功能：校验视觉布局严格匹配 DeepSeek-V4.1 视觉内核固定规格。
// 参数：layout 待检视觉布局。
// 返回值：无；不匹配时抛出 std::invalid_argument。
void requireLayout(const VisionLayout &layout) {
  if (layout != visionLayout(VisionTower::DeepSeek41, layout.outputHiddenSize) || !layout.outputHiddenSize)
    throw std::invalid_argument("DeepSeek-V4.1 vision kernels are specialized for its 32-block tower");
}

// 功能：校验 DeepSeek-V4.1 视觉编码器所有权重缓冲均已正确加载且尺寸合规。
// 参数：model 视觉权重集合。
// 返回值：无；任意权重缺失或越界时抛出 std::invalid_argument。
void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth)
    throw std::invalid_argument("DeepSeek-V4.1 vision tower holds " + std::to_string(model.blocks.size()) +
                                " blocks, needs " + std::to_string(layout.depth));
  const uint32_t hidden = layout.hiddenSize;
  const uint32_t inter = layout.intermediateSize;
  const uint32_t merged = layout.mergedHiddenSize;
  const uint32_t out = layout.outputHiddenSize;
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "ds41 vision patch embedding");
  for (const VisionBlock &block : model.blocks) {
    requireBytes(block.norm1.weight, uint64_t{hidden} * kBf16Bytes, "ds41 vision norm1");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "ds41 vision wqkv");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "ds41 vision wo");
    requireBytes(block.norm2.weight, uint64_t{hidden} * kBf16Bytes, "ds41 vision norm2");
    DenseLinear::requireWeights(block.upProjection, 2 * inter, hidden, "ds41 vision mlp.w1");
    DenseLinear::requireWeights(block.downProjection, hidden, inter, "ds41 vision mlp.w2");
  }
  requireBytes(model.mergerNorm.weight, uint64_t{hidden} * kBf16Bytes, "ds41 vision post norm");
  DenseLinear::requireWeights(model.mergerUpProjection, out, merged, "ds41 vision aligner.w1");
  DenseLinear::requireWeights(model.mergerDownProjection, out, out, "ds41 vision aligner.w2");
  requireBytes(model.imageDelimiters, uint64_t{3} * out * kBf16Bytes, "ds41 vision image delimiters");
}

} // namespace

uint64_t DeepSeek41Vision::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  requireLayout(layout);
  if (!maximumPatches || maximumPatches > kMaximumImagePatches)
    throw std::invalid_argument("DeepSeek-V4.1 vision scratch must cover 1 to kMaximumImagePatches patches");
  uint64_t total = 0;
  for (uint64_t bytes : scratchLayout(layout, maximumPatches)) {
    const uint64_t aligned = alignUp(bytes);
    if (aligned > std::numeric_limits<uint64_t>::max() - total)
      throw std::overflow_error("DeepSeek-V4.1 vision scratch byte count overflows");
    total += aligned;
  }
  return total;
}

DeepSeek41Vision::DeepSeek41Vision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches)
    : model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()) {
  const uint64_t total = scratchBytes(model.layout, maximumPatches);
  requireWeights(model);
  arena_ = backend.allocateBuffer(total, metal::BufferStorage::Shared, "ds41-vision-scratch");
  uint64_t cursor = 0;
  const auto layout = scratchLayout(model.layout, maximumPatches);
  for (uint32_t index = 0; index < layout.size(); ++index) {
    scratch_[index] = backend.view(arena_, cursor, layout[index]);
    cursor += alignUp(layout[index]);
  }
  if (cursor != total) throw std::logic_error("DeepSeek-V4.1 vision scratch arena mismatch");
}

void DeepSeek41Vision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                              const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.validFor(layout.patchSize) || grid.patches() > maximumPatches_)
    throw std::invalid_argument("image grid exceeds DeepSeek-V4.1 vision encoder");
  const uint32_t totalTokens = grid.tokensFor(layout.patchSize);
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "ds41 image pixel");
  requireBytes(embeddings, uint64_t{totalTokens} * layout.outputHiddenSize * kBf16Bytes, "ds41 image embedding");

  const uint32_t patches = static_cast<uint32_t>(grid.patches());
  const uint32_t paddedPatches = DenseLinear::paddedRows(patches);
  const uint32_t paddedKeys = DenseAttention::paddedKeys(patches);
  const uint32_t llmH = (grid.height + layout.spatialMerge - 1u) / layout.spatialMerge;
  const uint32_t llmW = (grid.width + layout.spatialMerge - 1u) / layout.spatialMerge;
  const uint32_t alignerRows = llmH * llmW;
  const uint32_t paddedAlignerRows = DenseLinear::paddedRows(alignerRows);
  const uint32_t hiddenSize = layout.hiddenSize;
  const uint32_t interSize = layout.intermediateSize;
  const float scale = 1.0F / std::sqrt(static_cast<float>(layout.headDimension));

  const VisionGridParams gridParams{grid.height, grid.width};
  const VisionQkvParams qkvParams{patches, paddedKeys};
  const DeepSeek41VisionRmsParams rmsParams{patches, paddedPatches, hiddenSize, SPLASH_DEEPSEEK41_VISION_NORM_EPSILON};
  const DeepSeek41VisionSwigluParams swigluParams{patches, paddedPatches, interSize, 0u};
  const DeepSeek41VisionUnfoldParams unfoldParams{grid.height, grid.width, alignerRows, paddedAlignerRows};
  const DeepSeek41VisionAssembleParams assembleParams{llmH, llmW, layout.outputHiddenSize, 0u};

  const auto plane = [&](Scratch tensor) {
    return HeadTensor{scratch(tensor), paddedKeys * layout.headDimension, layout.headDimension};
  };
  const DenseAttentionTensors attention{plane(Scratch::Queries), plane(Scratch::Keys), plane(Scratch::Values),
                                        {scratch(Scratch::Context), layout.headDimension, hiddenSize}};

  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &gateUp = scratch(Scratch::GateUp);
  const MetalBuffer &intermediate = scratch(Scratch::Intermediate);
  const MetalBuffer &context = scratch(Scratch::Context);

  // 1. 补丁切分与 2D RoPE / 残差流初始化，随后经 patch_embed 投影进入 fp32 残差流。
  graph.add("deepseek41_vision_patchify", {pixels, scratch(Scratch::Patches)}, gridParams, {paddedPatches, 1, 1},
            {256, 1, 1});
  graph.add("deepseek41_vision_prepare_rope", {hidden, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)},
            gridParams, {paddedPatches, 1, 1}, {256, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches), hidden,
             patches, DenseEpilogue::Residual);

  // 2. 32 层 ViT（RMSNorm -> QKV+2D RoPE -> 全双向注意力 -> wo 残差 -> RMSNorm -> SwiGLU MLP 残差）。
  for (const VisionBlock &block : model_.blocks) {
    graph.add("deepseek41_vision_rms_norm", {hidden, block.norm1.weight, normalized}, rmsParams, {paddedPatches, 1, 1},
              {256, 1, 1});
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, patches);
    graph.add("deepseek41_vision_qkv_prepare",
              {qkv, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin), scratch(Scratch::Queries),
               scratch(Scratch::Keys), scratch(Scratch::Values)},
              qkvParams, {paddedKeys, 1, 1}, {256, 1, 1});
    DenseAttention::add(graph, attention, layout.heads, layout.headDimension, patches, scale);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, patches, DenseEpilogue::Residual);

    graph.add("deepseek41_vision_rms_norm", {hidden, block.norm2.weight, normalized}, rmsParams, {paddedPatches, 1, 1},
              {256, 1, 1});
    dense_.add(graph, block.upProjection, 2 * interSize, hiddenSize, normalized, gateUp, patches);
    graph.add("deepseek41_vision_swiglu", {gateUp, intermediate}, swigluParams, {paddedPatches, 1, 1}, {256, 1, 1});
    dense_.add(graph, block.downProjection, hiddenSize, interSize, intermediate, hidden, patches,
               DenseEpilogue::Residual);
  }

  // 3. 后 RMSNorm -> 3x3 空间展开 -> 2 层 Aligner MLP（GELU）-> 拼装边界符输出。
  graph.add("deepseek41_vision_rms_norm", {hidden, model_.mergerNorm.weight, normalized}, rmsParams,
            {paddedPatches, 1, 1}, {256, 1, 1});
  graph.add("deepseek41_vision_aligner_unfold", {normalized, scratch(Scratch::AlignerIn)}, unfoldParams,
            {paddedAlignerRows, 1, 1}, {256, 1, 1});
  dense_.add(graph, model_.mergerUpProjection, layout.outputHiddenSize, layout.mergedHiddenSize,
             scratch(Scratch::AlignerIn), scratch(Scratch::AlignerMid), alignerRows, DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerDownProjection, layout.outputHiddenSize, layout.outputHiddenSize,
             scratch(Scratch::AlignerMid), scratch(Scratch::AlignerOut), alignerRows);
  graph.add("deepseek41_vision_assemble_span",
            {scratch(Scratch::AlignerOut), model_.imageDelimiters, embeddings}, assembleParams, {totalTokens, 1, 1},
            {256, 1, 1});
}

} // namespace splash::ops
