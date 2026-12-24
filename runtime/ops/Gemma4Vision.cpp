#include "Gemma4Vision.hpp"

#include "Checked.hpp"
#include "metal/abi/DenseAttention.h"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

constexpr uint64_t kBf16Bytes = 2;
constexpr uint64_t kFloatBytes = 4;

// The tower gemma4_vision.metal is specialized for, but its depth; its
// projections' sizes are DenseLinear's to check (requireWeights).
constexpr VisionLayout kTower = kGemma4VisionLayout;
constexpr uint32_t kQkDimension = splash_dense_attention_padded(kTower.headDimension);
constexpr uint32_t kWindow = kTower.spatialMerge * kTower.spatialMerge;
static_assert(kTower.spatialMerge == SPLASH_GEMMA4_VISION_POOL && kTower.positionGridSide ==
                  SPLASH_GEMMA4_VISION_TABLE_ROWS && kTower.heads * kTower.headDimension == kTower.hiddenSize,
              "Gemma 4 vision kernels' assumptions");

// Scratch tensor byte sizes for one encoder sized to maximumPatches. The
// projections read whole row tiles, attention reads whole key tiles, and the
// projector reads the pooled rows.
std::array<uint64_t, 13> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t padded = DenseAttention::paddedKeys(maximumPatches);
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t headRows = uint64_t{layout.heads} * padded;
  return {
      rows * layout.paddedPatchDimension * kBf16Bytes,                                // Patches
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,                  // RopeCos
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,                  // RopeSin
      rows * hidden * kFloatBytes,                                                    // Hidden
      rows * hidden * kBf16Bytes,                                                     // Normalized
      rows * 3 * hidden * kBf16Bytes,                                                 // Qkv
      rows * layout.paddedIntermediateSize * kBf16Bytes,                              // Gate
      rows * layout.paddedIntermediateSize * kBf16Bytes,                              // Up
      headRows * kQkDimension * kBf16Bytes,                                           // Queries
      headRows * kQkDimension * kBf16Bytes,                                           // Keys
      headRows * layout.headDimension * kBf16Bytes,                                   // Values
      rows * hidden * kBf16Bytes,                                                     // Context
      uint64_t{DenseLinear::paddedRows(maximumPatches / kWindow)} * hidden * kBf16Bytes, // Pooled
  };
}

void requireLayout(const VisionLayout &layout) {
  VisionLayout tower = layout;
  tower.depth = kTower.depth;
  if (tower != visionLayout(VisionTower::Gemma4, layout.outputHiddenSize) || !layout.depth ||
      !layout.outputHiddenSize)
    throw std::invalid_argument("Gemma 4 vision kernels are specialized for its tower of width 1152");
}

// Every weight the kernels read: bf16 [output][input] matrices with zero
// biases, the blocks' RMS norm weights (their LayerNormWeights' weight alone)
// and q/k norms, the two position tables, the standardization and the
// projector.
void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth)
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  const uint32_t hidden = layout.hiddenSize, ffn = layout.paddedIntermediateSize;
  const uint64_t row = uint64_t{hidden} * kBf16Bytes;
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "vision patch embedding");
  requireBytes(model.positionTable, 2 * uint64_t{layout.positionGridSide} * row, "vision position tables");
  requireBytes(model.standardBias, row, "vision standardization bias");
  requireBytes(model.standardScale, row, "vision standardization scale");
  for (const VisionBlock &block : model.blocks) {
    requireBytes(block.norm1.weight, row, "vision input norm");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "vision q/k/v");
    requireBytes(block.queryNorm, uint64_t{layout.headDimension} * kBf16Bytes, "vision query norm");
    requireBytes(block.keyNorm, uint64_t{layout.headDimension} * kBf16Bytes, "vision key norm");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    requireBytes(block.postAttentionNorm, row, "vision post-attention norm");
    requireBytes(block.norm2.weight, row, "vision pre-feed-forward norm");
    DenseLinear::requireWeights(block.gateProjection, ffn, hidden, "vision gate projection");
    DenseLinear::requireWeights(block.upProjection, ffn, hidden, "vision up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, ffn, "vision down projection");
    requireBytes(block.postFeedForwardNorm, row, "vision post-feed-forward norm");
  }
  DenseLinear::requireWeights(model.mergerDownProjection, layout.outputHiddenSize, hidden, "vision projector");
}

} // namespace

uint64_t Gemma4Vision::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  requireLayout(layout);
  if (maximumPatches < kWindow) throw std::invalid_argument("vision scratch must cover a pooling window");
  uint64_t total = 0;
  for (uint64_t bytes : scratchLayout(layout, maximumPatches)) {
    const uint64_t aligned = alignUp(bytes);
    if (aligned > std::numeric_limits<uint64_t>::max() - total)
      throw std::overflow_error("vision scratch byte count overflows");
    total += aligned;
  }
  return total;
}

Gemma4Vision::Gemma4Vision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches)
    : model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()) {
  const uint64_t total = scratchBytes(model.layout, maximumPatches);
  requireWeights(model);
  // New backend buffers are zero-filled, so padding rows read by whole tiles
  // start finite.
  arena_ = backend.allocateBuffer(total, metal::BufferStorage::Shared, "vision-scratch");
  uint64_t cursor = 0;
  const auto layout = scratchLayout(model.layout, maximumPatches);
  for (uint32_t index = 0; index < layout.size(); ++index) {
    scratch_[index] = backend.view(arena_, cursor, layout[index]);
    cursor += alignUp(layout[index]);
  }
  if (cursor != total) throw std::logic_error("vision scratch arena mismatch");
}

void Gemma4Vision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                          const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid(layout.spatialMerge) || grid.patches() > maximumPatches_)
    throw std::invalid_argument("image grid exceeds the vision encoder");
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  const uint32_t merged = grid.mergedTokens(layout.spatialMerge);
  requireBytes(embeddings, uint64_t{merged} * layout.outputHiddenSize * kBf16Bytes, "image embedding");

  const auto tokens = static_cast<uint32_t>(grid.patches());
  const uint32_t padded = DenseAttention::paddedKeys(tokens);
  const uint32_t hiddenSize = layout.hiddenSize, ffn = layout.paddedIntermediateSize;
  const VisionGridParams gridParams{grid.height, grid.width};
  const VisionQkvParams qkvParams{tokens, padded};
  const auto plane = [&](Scratch tensor, uint32_t width) {
    return HeadTensor{scratch(tensor), padded * width, width};
  };
  const DenseAttentionTensors attention{plane(Scratch::Queries, kQkDimension), plane(Scratch::Keys, kQkDimension),
                                        plane(Scratch::Values, layout.headDimension),
                                        {scratch(Scratch::Context), layout.headDimension, hiddenSize}};
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &gate = scratch(Scratch::Gate);
  const MetalBuffer &up = scratch(Scratch::Up);
  const MetalBuffer &context = scratch(Scratch::Context);

  graph.add("gemma4_vision_patchify", {pixels, scratch(Scratch::Patches)}, gridParams, {tokens, 1, 1});
  // The positions start the residual stream the patch embedding adds to.
  graph.add("gemma4_vision_prepare_positions",
            {model_.positionTable, hidden, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)}, gridParams,
            {tokens, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches), hidden,
             tokens, DenseEpilogue::Residual);

  for (const VisionBlock &block : model_.blocks) {
    graph.add("gemma4_vision_rms_norm", {hidden, block.norm1.weight, normalized}, {tokens, 1, 1});
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, tokens);
    graph.add("gemma4_vision_qkv_prepare",
              {qkv, block.queryNorm, block.keyNorm, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin),
               scratch(Scratch::Queries), scratch(Scratch::Keys), scratch(Scratch::Values)},
              qkvParams, {padded, 1, 1});
    // Every patch attends every patch of the image, unscaled: the q/k norms
    // set the logits' size.
    DenseAttention::add(graph, attention, layout.heads, layout.headDimension, tokens, 1.0F);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, normalized, tokens);
    graph.add("gemma4_vision_norm_add", {normalized, block.postAttentionNorm, hidden}, {tokens, 1, 1});
    graph.add("gemma4_vision_rms_norm", {hidden, block.norm2.weight, normalized}, {tokens, 1, 1});
    dense_.add(graph, block.gateProjection, ffn, hiddenSize, normalized, gate, tokens, DenseEpilogue::GeluTanh);
    dense_.add(graph, block.upProjection, ffn, hiddenSize, normalized, up, tokens);
    graph.add("gemma4_vision_gate_multiply", {gate, up}, ffn, {tokens, 1, 1});
    dense_.add(graph, block.downProjection, hiddenSize, ffn, gate, normalized, tokens);
    graph.add("gemma4_vision_norm_add", {normalized, block.postFeedForwardNorm, hidden}, {tokens, 1, 1});
  }

  // Each window's nine consecutive rows into its soft token's projector input.
  graph.add("gemma4_vision_pool", {hidden, model_.standardBias, model_.standardScale, scratch(Scratch::Pooled)},
            {merged, 1, 1});
  dense_.add(graph, model_.mergerDownProjection, layout.outputHiddenSize, hiddenSize, scratch(Scratch::Pooled),
             embeddings, merged);
}

} // namespace splash::ops
