#include "InklingVision.hpp"

#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

// The one tower inkling_vision.metal is specialized for. Its heads need no padding for the dense attention.
constexpr VisionLayout kTower = kInklingVisionLayout;
static_assert(kTower.headDimension == 64 && kTower.heads * kTower.headDimension == kTower.hiddenSize &&
                  kTower.mergedHiddenSize == kTower.hiddenSize * kTower.spatialMerge * kTower.spatialMerge,
              "Inkling vision kernels' assumptions");

// Sized for maximumPatches and the class token. Projections and the merger read whole row tiles, attention whole key
// tiles; the merger reuses the normalized and q/k/v rows.
std::array<uint64_t, 11> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint32_t tokens = maximumPatches + 1;
  const uint64_t rows = DenseLinear::paddedRows(tokens);
  const uint64_t padded = DenseAttention::paddedKeys(tokens);
  const uint64_t mergedRows = DenseLinear::paddedRows(maximumPatches / 4);
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t headRows = uint64_t{layout.heads} * padded;
  return {
      rows * layout.paddedPatchDimension * kBf16Bytes,                                // Patches
      uint64_t{tokens} * layout.headDimension * kFloatBytes,                          // RopeCos
      uint64_t{tokens} * layout.headDimension * kFloatBytes,                          // RopeSin
      rows * hidden * kFloatBytes,                                                    // Hidden
      std::max(rows * hidden, mergedRows * layout.mergedHiddenSize) * kBf16Bytes,     // Normalized
      std::max(rows * 3 * hidden, mergedRows * layout.mergedHiddenSize) * kBf16Bytes, // Qkv
      rows * layout.intermediateSize * kBf16Bytes,                                    // Intermediate
      headRows * layout.headDimension * kBf16Bytes,                                   // Queries
      headRows * layout.headDimension * kBf16Bytes,                                   // Keys
      headRows * layout.headDimension * kBf16Bytes,                                   // Values
      rows * hidden * kBf16Bytes,                                                     // Context
  };
}

void requireLayout(const VisionLayout &layout) {
  if (layout.tower != VisionTower::Inkling || !kernelsTake(layout))
    throw std::invalid_argument("Inkling vision kernels are specialized for its 23-block tower");
}

void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth)
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  const uint32_t hidden = layout.hiddenSize, merged = layout.mergedHiddenSize;
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "vision patch embedding");
  requireBytes(model.positionTable,
               uint64_t{layout.positionGridSide} * layout.positionGridSide * hidden * kBf16Bytes,
               "vision position table");
  requireBytes(model.classToken, 2 * uint64_t{hidden} * kBf16Bytes, "vision class token");
  Normalization::requireLayer(model.inputNorm, hidden, "vision input norm");
  for (const VisionBlock &block : model.blocks) {
    Normalization::requireLayer(block.norm1, hidden, "vision attention norm");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "vision q/k/v");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    requireBytes(block.projection.scale, uint64_t{hidden} * kBf16Bytes, "vision attention projection scale");
    Normalization::requireLayer(block.norm2, hidden, "vision MLP norm");
    DenseLinear::requireWeights(block.upProjection, layout.intermediateSize, hidden, "vision up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, layout.intermediateSize, "vision down projection");
    requireBytes(block.downProjection.scale, uint64_t{hidden} * kBf16Bytes, "vision down projection scale");
  }
  DenseLinear::requireWeights(model.mergerUpProjection, merged, merged, "vision merger up projection");
  DenseLinear::requireWeights(model.mergerDownProjection, layout.outputHiddenSize, merged,
                              "vision merger down projection");
}

} // namespace

uint64_t InklingVision::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  requireLayout(layout);
  requireEncoderPatches(maximumPatches);
  static_assert(std::tuple_size_v<decltype(scratchLayout(layout, maximumPatches))> ==
                static_cast<size_t>(Scratch::Count));
  return ScratchArena::bytes(scratchLayout(layout, maximumPatches));
}

InklingVision::InklingVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches)
    : model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()),
      attention_(backend.capabilities()) {
  static_cast<void>(scratchBytes(model.layout, maximumPatches));
  requireWeights(model);
  arena_ = ScratchArena(backend, scratchLayout(model.layout, maximumPatches));
}

void InklingVision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                           const MetalBuffer &embeddings, EncoderBlocks blocks) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid() || grid.patches() > maximumPatches_)
    throw std::invalid_argument("image grid exceeds the vision encoder");
  if (grid.frames != 1)
    throw std::invalid_argument("Inkling's vision encoder takes images of one frame");
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  requireBytes(embeddings, uint64_t{grid.mergedTokens()} * layout.outputHiddenSize * kBf16Bytes, "image embedding");

  const auto patches = static_cast<uint32_t>(grid.patches());
  // The patches and the class token after them.
  const uint32_t tokens = patches + 1;
  const uint32_t padded = DenseAttention::paddedKeys(tokens);
  const uint32_t merged = grid.mergedTokens();
  const uint32_t hiddenSize = layout.hiddenSize;
  const float epsilon = static_cast<float>(SPLASH_INKLING_VISION_NORM_EPSILON);
  const VisionGridParams gridParams{grid.height, grid.width};
  const VisionQkvParams qkvParams{tokens, padded};
  // The output goes straight to the rows the projection reads.
  const auto plane = [&](Scratch tensor) {
    return HeadTensor{scratch(tensor), padded * layout.headDimension, layout.headDimension};
  };
  const DenseAttentionTensors attention{plane(Scratch::Queries), plane(Scratch::Keys), plane(Scratch::Values),
                                        {scratch(Scratch::Context), layout.headDimension, hiddenSize}};
  const float scale = 1.0F / std::sqrt(static_cast<float>(layout.headDimension));
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &context = scratch(Scratch::Context);

  if (!blocks.first) {
    // A grid without a content size is all content.
    const uint32_t patch = layout.patchSize;
    const InklingPatchifyParams patchify{grid.width,
                                         grid.contentHeight ? grid.contentHeight : grid.height * patch,
                                         grid.contentWidth ? grid.contentWidth : grid.width * patch};
    graph.add("inkling_vision_patchify", {pixels, scratch(Scratch::Patches)}, patchify, {patches, 1, 1});
    // The patch embedding adds to rows that already hold the positions and the class token.
    graph.add("inkling_vision_prepare_positions",
              {model_.positionTable, model_.classToken, hidden, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)},
              gridParams, {tokens, 1, 1});
    dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches),
               hidden, patches, DenseEpilogue::Residual);
    Normalization::addLayer(graph, hidden, model_.inputNorm, hidden, hiddenSize, tokens, epsilon,
                            FloatOutput::Float32);
  }

  for (uint32_t index = blocks.first; index < blocks.end; ++index) {
    const VisionBlock &block = model_.blocks[index];
    Normalization::addLayer(graph, hidden, block.norm1, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, tokens);
    // Zeroes the padded key tokens too, so that every key tile is finite under the softmax mask.
    graph.add("inkling_vision_qkv_prepare",
              {qkv, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin), scratch(Scratch::Queries),
               scratch(Scratch::Keys), scratch(Scratch::Values)},
              qkvParams, {padded, 1, 1});
    attention_.add(graph, attention, layout.heads, layout.headDimension, tokens, scale);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens,
               DenseEpilogue::ScaledResidual);
    Normalization::addLayer(graph, hidden, block.norm2, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.upProjection, layout.intermediateSize, hiddenSize, normalized,
               scratch(Scratch::Intermediate), tokens, DenseEpilogue::GeluErf);
    dense_.add(graph, block.downProjection, hiddenSize, layout.intermediateSize, scratch(Scratch::Intermediate), hidden,
               tokens, DenseEpilogue::ScaledResidual);
  }

  if (blocks.end < layout.depth)
    return;
  // Four consecutive block-major patches form one merged token.
  graph.add("inkling_vision_patch_rows", {hidden, normalized}, {patches, 1, 1});
  dense_.add(graph, model_.mergerUpProjection, layout.mergedHiddenSize, layout.mergedHiddenSize, normalized, qkv,
             merged, DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerDownProjection, layout.outputHiddenSize, layout.mergedHiddenSize, qkv, embeddings,
             merged);
}

} // namespace splash::ops
