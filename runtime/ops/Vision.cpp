#include "Vision.hpp"

#include "Checked.hpp"
#include "metal/abi/DenseAttention.h"
#include "metal/abi/Normalization.h"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"
#include "ops/InklingVision.hpp"
#include "ops/MuseGlimmerVision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

constexpr uint64_t kBf16Bytes = 2;
constexpr uint64_t kFloatBytes = 4;

// The vision towers the kernels are specialized for; their projections'
// sizes are DenseLinear's to check (requireWeights).
constexpr VisionLayout kTower{};
constexpr VisionLayout kHy4Tower = kHy4VisionLayout;
static_assert(kHy4Tower.hiddenSize == kTower.hiddenSize && kHy4Tower.headDimension == kTower.headDimension,
              "Hy4's tower shares the Qwen tower's kernels but its patchify, positions and merger norm");

bool hy4(const VisionLayout &layout) noexcept { return layout.tower == VisionTower::Hy4; }
// Queries and keys of the tower's heads as the dense attention reads them.
constexpr uint32_t kQkDimension = splash_dense_attention_padded(kTower.headDimension);

// Scratch tensor byte sizes for one encoder sized to maximumPatches. The
// projections read whole row tiles, attention reads whole key tiles, and the
// merger reads the normalized rows as (patches / 4, 4608).
std::array<uint64_t, 11> scratchLayout(const VisionLayout &layout,
                                       uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t padded = DenseAttention::paddedKeys(maximumPatches);
  const uint64_t mergedRows = DenseLinear::paddedRows(maximumPatches / 4);
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t headRows = uint64_t{layout.heads} * padded;
  return {
      rows * layout.patchDimension * kBf16Bytes,                 // Patches
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes, // RopeCos
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes, // RopeSin
      rows * hidden * kFloatBytes,                               // Hidden
      std::max(rows * hidden, mergedRows * layout.mergedHiddenSize) *
          kBf16Bytes,                                            // Normalized
      std::max(rows * 3 * hidden, mergedRows * layout.mergedHiddenSize) *
          kBf16Bytes,                                            // Qkv
      rows * layout.paddedIntermediateSize * kBf16Bytes,         // Intermediate
      headRows * kQkDimension * kBf16Bytes,                      // Queries
      headRows * kQkDimension * kBf16Bytes,                      // Keys
      headRows * layout.headDimension * kBf16Bytes,              // Values
      rows * hidden * kBf16Bytes,                                // Context
  };
}

void requireLayout(const VisionLayout &layout) {
  // The targets of a tower share it; only the language-space projection
  // width varies with the text model (kernelsTake).
  if ((layout.tower != VisionTower::Qwen && !hy4(layout)) || !kernelsTake(layout)) {
    throw std::invalid_argument(
        "vision kernels are specialized for the Qwen3.5 and Hy4 27-block towers");
  }
}

// Every weight of the tower the kernels read, in each of its layout's blocks:
// bf16 [output][input] matrices with a bias per output, a LayerNorm's weight
// and bias per hidden value, and the learned position of every cell of the
// grid.
void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth) {
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  }
  const uint32_t hidden = layout.hiddenSize, merged = layout.mergedHiddenSize;
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.patchDimension, "vision patch embedding");
  requireBytes(model.positionTable,
               uint64_t{layout.positionGridSide} * layout.positionGridSide * hidden * kBf16Bytes,
               "vision position table");
  for (const VisionBlock &block : model.blocks) {
    Normalization::requireLayer(block.norm1, hidden, "vision attention norm");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "vision q/k/v");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    Normalization::requireLayer(block.norm2, hidden, "vision MLP norm");
    DenseLinear::requireWeights(block.upProjection, layout.paddedIntermediateSize, hidden, "vision up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, layout.paddedIntermediateSize, "vision down projection");
  }
  Normalization::requireLayer(model.mergerNorm, hidden, "vision merger norm");
  DenseLinear::requireWeights(model.mergerUpProjection, merged, merged, "vision merger up projection");
  DenseLinear::requireWeights(model.mergerDownProjection, layout.outputHiddenSize, merged,
                              "vision merger down projection");
  if (hy4(layout))
    requireBytes(model.newline, uint64_t{layout.outputHiddenSize} * kBf16Bytes, "vision newline embedding");
}

} // namespace

void requireEncoderPatches(uint32_t maximumPatches) {
  if (!maximumPatches || maximumPatches % 4)
    throw std::invalid_argument("vision scratch must cover a positive multiple of four patches");
}

uint64_t ScratchArena::bytes(std::span<const uint64_t> sizes) {
  uint64_t total = 0;
  for (const uint64_t size : sizes) {
    // A size within a page of 2^64 would round up past it, to 0.
    if (size > std::numeric_limits<uint64_t>::max() - (kHostPageBytes - 1))
      throw std::overflow_error("vision scratch byte count overflows");
    const uint64_t aligned = alignUp(size);
    if (aligned > std::numeric_limits<uint64_t>::max() - total)
      throw std::overflow_error("vision scratch byte count overflows");
    total += aligned;
  }
  return total;
}

ScratchArena::ScratchArena(metal::MetalBackend &backend, std::span<const uint64_t> sizes)
    : arena_(backend.allocateBuffer(bytes(sizes), metal::BufferStorage::Shared, "vision-scratch")) {
  uint64_t cursor = 0;
  for (const uint64_t size : sizes) {
    views_.push_back(backend.view(arena_, cursor, size));
    cursor += alignUp(size);
  }
}

// Whole pages, each tower's the sum of its tensors' (alignUp), so the arena
// Metal allocates is as large (arenaBytes).
uint64_t ImageEncoder::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  if (layout.tower == VisionTower::MuseGlimmer) return MuseGlimmerVision::scratchBytes(layout, maximumPatches);
  return layout.tower == VisionTower::Inkling ? InklingVision::scratchBytes(layout, maximumPatches)
                                              : Vision::scratchBytes(layout, maximumPatches);
}

std::shared_ptr<ImageEncoder> ImageEncoder::make(metal::MetalBackend &backend, const VisionWeights &model,
                                                 uint32_t maximumPatches) {
  if (model.layout.tower == VisionTower::Inkling)
    return std::make_shared<InklingVision>(backend, model, maximumPatches);
  if (model.layout.tower == VisionTower::MuseGlimmer)
    return std::make_shared<MuseGlimmerVision>(backend, model, maximumPatches);
  return std::make_shared<Vision>(backend, model, maximumPatches);
}

// An image's kernels differ from another's only in the projections' tiles,
// which the graph's alternates add (DenseLinear::add).
void ImageEncoder::preparePipelines(metal::MetalBackend &backend, const VisionWeights &model) {
  // A tower its kernels do not take encodes no image: make refuses it, by
  // the same rule.
  if (!kernelsTake(model.layout))
    return;
  constexpr ImageGrid grid{2, 2};
  const std::shared_ptr<ImageEncoder> encoder = make(backend, model, static_cast<uint32_t>(grid.patches()));
  const MetalBuffer pixels =
      backend.allocateBuffer(grid.pixelBytes(model.layout.patchSize), metal::BufferStorage::Shared, "image pixels");
  const MetalBuffer embeddings =
      backend.allocateBuffer(uint64_t{embeddingRows(model.layout, grid)} * model.layout.outputHiddenSize * kBf16Bytes,
                             metal::BufferStorage::Private, "image embeddings");
  CommandGraph graph;
  graph.prepareAlternates();
  encoder->encode(graph, grid, pixels, embeddings);
  backend.preparePipelines(graph.dispatches());
}

uint64_t Vision::scratchBytes(const VisionLayout &layout,
                              uint32_t maximumPatches) {
  requireLayout(layout);
  requireEncoderPatches(maximumPatches);
  // A tensor of each Scratch, in their order.
  static_assert(std::tuple_size_v<decltype(scratchLayout(layout, maximumPatches))> ==
                static_cast<size_t>(Scratch::Count));
  return ScratchArena::bytes(scratchLayout(layout, maximumPatches));
}

Vision::Vision(metal::MetalBackend &backend, const VisionWeights &model,
               uint32_t maximumPatches)
    : model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()) {
  // Its layout, patches and scratch's size first, then its weights.
  static_cast<void>(scratchBytes(model.layout, maximumPatches));
  requireWeights(model);
  arena_ = ScratchArena(backend, scratchLayout(model.layout, maximumPatches));
}

void Vision::encode(CommandGraph &graph, ImageGrid grid,
                    const MetalBuffer &pixels,
                    const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid() || grid.patches() > maximumPatches_) {
    throw std::invalid_argument("image grid exceeds the vision encoder");
  }
  if (grid.frames != 1)
    throw std::invalid_argument("the vision encoder takes images of one frame");
  const auto tokens = static_cast<uint32_t>(grid.patches());
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  requireBytes(embeddings, uint64_t{embeddingRows(layout, grid)} * layout.outputHiddenSize * kBf16Bytes,
               "image embedding");
  const bool hy4Tower = hy4(layout);

  const uint32_t padded = DenseAttention::paddedKeys(tokens);
  const uint32_t merged = grid.mergedTokens();
  const uint32_t hiddenSize = layout.hiddenSize;
  const float epsilon = static_cast<float>(hy4Tower ? SPLASH_HY4_VISION_NORM_EPSILON : SPLASH_VISION_NORM_EPSILON);
  const VisionGridParams gridParams{grid.height, grid.width};
  const VisionQkvParams qkvParams{tokens, padded};
  // vision_qkv_prepare's per-head planes of every padded token: queries and
  // keys padded to 80 dimensions, values of 72. The output goes straight to
  // the context rows the projection reads, each head's 72 dimensions after
  // the heads before it.
  const auto plane = [&](Scratch tensor, uint32_t width) {
    return HeadTensor{scratch(tensor), padded * width, width};
  };
  const DenseAttentionTensors attention{plane(Scratch::Queries, kQkDimension), plane(Scratch::Keys, kQkDimension),
                                        plane(Scratch::Values, layout.headDimension),
                                        {scratch(Scratch::Context), layout.headDimension, layout.hiddenSize}};
  const float scale = 1.0F / std::sqrt(static_cast<float>(layout.headDimension));
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &context = scratch(Scratch::Context);

  graph.add(hy4Tower ? "hy4_vision_patchify" : "vision_patchify", {pixels, scratch(Scratch::Patches)}, gridParams,
            {tokens, 1, 1});
  // The positions start the residual stream the patch embedding adds to.
  graph.add(hy4Tower ? "hy4_vision_prepare_positions" : "vision_prepare_positions",
            {model_.positionTable, hidden, scratch(Scratch::RopeCos),
             scratch(Scratch::RopeSin)},
            gridParams, {tokens, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.patchDimension, scratch(Scratch::Patches),
             hidden, tokens, DenseEpilogue::Residual);

  for (const VisionBlock &block : model_.blocks) {
    Normalization::addLayer(graph, hidden, block.norm1, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, tokens);
    // Padded key tokens are zeroed by the prepare pass so every 128-key tile
    // is finite under the softmax mask.
    graph.add("vision_qkv_prepare",
              {qkv, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin),
               scratch(Scratch::Queries), scratch(Scratch::Keys),
               scratch(Scratch::Values)},
              qkvParams, {padded, 1, 1});
    // Every patch attends every patch of the image.
    DenseAttention::add(graph, attention, layout.heads, layout.headDimension, tokens, scale);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens, DenseEpilogue::Residual);
    Normalization::addLayer(graph, hidden, block.norm2, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.upProjection, layout.paddedIntermediateSize, hiddenSize, normalized,
               scratch(Scratch::Intermediate), tokens, DenseEpilogue::GeluTanh);
    dense_.add(graph, block.downProjection, hiddenSize, layout.paddedIntermediateSize,
               scratch(Scratch::Intermediate), hidden, tokens, DenseEpilogue::Residual);
  }

  // The merger reads the normalized rows as (merged, 4608): four consecutive
  // block-major patches form one merged token. Hy4's merger norm is an
  // RMSNorm, and its 2x2 stride-2 conv is this up projection, its weight in
  // the image ordered (row, col, channel) as the patches of a merged token are.
  if (hy4Tower) {
    requireBytes(normalized, uint64_t{tokens} * hiddenSize * kBf16Bytes, "vision merger norm output");
    graph.add("hy4_vision_rms_norm", {hidden, model_.mergerNorm.weight, normalized},
              LayerNormParams{hiddenSize, epsilon}, {tokens, 1, 1});
  } else {
    Normalization::addLayer(graph, hidden, model_.mergerNorm, normalized, hiddenSize, tokens, epsilon);
  }
  dense_.add(graph, model_.mergerUpProjection, layout.mergedHiddenSize, layout.mergedHiddenSize, normalized,
             qkv, merged, DenseEpilogue::GeluErf);
  // Hy4's merged rows go through the normalized scratch, which the up
  // projection has read, to be written between its newline rows.
  dense_.add(graph, model_.mergerDownProjection, layout.outputHiddenSize, layout.mergedHiddenSize, qkv,
             hy4Tower ? normalized : embeddings, merged);
  if (hy4Tower)
    graph.add("hy4_vision_newlines", {normalized, model_.newline, embeddings},
              VisionNewlineParams{grid.width / 2, layout.outputHiddenSize}, {grid.tokens(true), 1, 1});
}

} // namespace splash::ops
