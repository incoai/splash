#include "Vision.hpp"

#include "Checked.hpp"
#include "metal/abi/DenseAttention.h"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"
#include "ops/InklingVision.hpp"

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

// The vision towers the kernels are specialized for; their projections'
// sizes are DenseLinear's to check (requireWeights). Qwen's
// 27 blocks of 1152 (Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-9B) and
// Qwen3.5-4B's 24 of 1024 (vision.metal's _h1024_d64 kernels).
constexpr VisionLayout kTower{};
constexpr VisionLayout kSmallTower = kQwen3_5SmallVisionLayout;
// Queries and keys of a tower's heads as the dense attention reads them
// (72 padded to 80, 64 as it is).
constexpr uint32_t qkDimension(const VisionLayout &layout) noexcept {
  return splash_dense_attention_padded(layout.headDimension);
}
static_assert(qkDimension(kTower) == 80 && qkDimension(kSmallTower) == 64);

// The tower a layout names, whatever text width it projects into and
// whatever type its attention keeps (only the 27-block tower has the fp32
// kernels: requireLayout).
const VisionLayout *towerOf(const VisionLayout &layout) noexcept {
  for (const VisionLayout *tower : {&kTower, &kSmallTower}) {
    VisionLayout candidate = layout;
    candidate.outputHiddenSize = tower->outputHiddenSize;
    candidate.fp32Attention = tower->fp32Attention;
    if (candidate == *tower) return tower;
  }
  return nullptr;
}

// A kernel's name for the layout's tower: the 27-block tower's unsuffixed.
std::string towerKernel(const VisionLayout &layout, const char *name) {
  return std::string(name) + (towerOf(layout) == &kSmallTower ? "_h1024_d64" : "");
}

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
  const uint64_t qkvBytes = layout.fp32Attention ? kFloatBytes : kBf16Bytes;
  return {
      rows * layout.patchDimension * kBf16Bytes,                 // Patches
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes, // RopeCos
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes, // RopeSin
      rows * hidden * kFloatBytes,                               // Hidden
      std::max(rows * hidden, mergedRows * layout.mergedHiddenSize) *
          kBf16Bytes,                                            // Normalized
      std::max(rows * 3 * hidden * qkvBytes,
               mergedRows * layout.mergedHiddenSize * kBf16Bytes), // Qkv
      rows * layout.paddedIntermediateSize * kBf16Bytes,         // Intermediate
      headRows * qkDimension(layout) * qkvBytes,                 // Queries
      headRows * qkDimension(layout) * qkvBytes,                 // Keys
      headRows * layout.headDimension * qkvBytes,                // Values
      rows * hidden * kBf16Bytes,                                // Context
  };
}

void requireLayout(const VisionLayout &layout) {
  // Two Qwen towers have kernels: the 27 blocks of 1152 and Qwen3.5-4B's 24
  // of 1024 (towerOf). The language-space projection width is the text
  // model's.
  if (!towerOf(layout) || !layout.outputHiddenSize) {
    throw std::invalid_argument(
        "vision kernels are specialized for the Qwen3.5 27-block tower and Qwen3.5-4B's 24-block one");
  }
  if (layout.fp32Attention && towerOf(layout) != &kTower) {
    throw std::invalid_argument("fp32 vision attention has kernels for the Qwen3.5 27-block tower only");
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
}

} // namespace

// Whole pages, each tower's the sum of its tensors' (alignUp), so the arena
// Metal allocates is as large (arenaBytes).
uint64_t ImageEncoder::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  return layout.tower == VisionTower::Inkling ? InklingVision::scratchBytes(layout, maximumPatches)
                                              : Vision::scratchBytes(layout, maximumPatches);
}

std::shared_ptr<ImageEncoder> ImageEncoder::make(metal::MetalBackend &backend, const VisionWeights &model,
                                                 uint32_t maximumPatches) {
  if (model.layout.tower == VisionTower::Inkling)
    return std::make_shared<InklingVision>(backend, model, maximumPatches);
  return std::make_shared<Vision>(backend, model, maximumPatches);
}

// An image's kernels differ from another's only in the projections' tiles,
// which the graph's alternates add (DenseLinear::add).
void ImageEncoder::preparePipelines(metal::MetalBackend &backend, const VisionWeights &model) {
  // A tower of another layout than its kernels' encodes no image: make
  // refuses it.
  if (model.layout != visionLayout(model.layout.tower, model.layout.outputHiddenSize))
    return;
  constexpr ImageGrid grid{2, 2};
  const std::shared_ptr<ImageEncoder> encoder = make(backend, model, static_cast<uint32_t>(grid.patches()));
  const MetalBuffer pixels =
      backend.allocateBuffer(grid.pixelBytes(model.layout.patchSize), metal::BufferStorage::Shared, "image pixels");
  const MetalBuffer embeddings =
      backend.allocateBuffer(uint64_t{grid.mergedTokens()} * model.layout.outputHiddenSize * kBf16Bytes,
                             metal::BufferStorage::Private, "image embeddings");
  CommandGraph graph;
  graph.prepareAlternates();
  encoder->encode(graph, grid, pixels, embeddings);
  backend.preparePipelines(graph.dispatches());
}

uint64_t Vision::scratchBytes(const VisionLayout &layout,
                              uint32_t maximumPatches) {
  requireLayout(layout);
  if (!maximumPatches || maximumPatches % 4) {
    throw std::invalid_argument(
        "vision scratch must cover a positive multiple of four patches");
  }
  uint64_t total = 0;
  for (uint64_t bytes : scratchLayout(layout, maximumPatches)) {
    const uint64_t aligned = alignUp(bytes);
    if (aligned > std::numeric_limits<uint64_t>::max() - total) {
      throw std::overflow_error("vision scratch byte count overflows");
    }
    total += aligned;
  }
  return total;
}

Vision::Vision(metal::MetalBackend &backend, const VisionWeights &model,
               uint32_t maximumPatches)
    : model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()) {
  const uint64_t total = scratchBytes(model.layout, maximumPatches);
  requireWeights(model);
  // New backend buffers are zero-filled, so padding rows read by whole tiles
  // start finite.
  arena_ = backend.allocateBuffer(total, metal::BufferStorage::Shared,
                                  "vision-scratch");
  uint64_t cursor = 0;
  const auto layout = scratchLayout(model.layout, maximumPatches);
  for (uint32_t index = 0; index < layout.size(); ++index) {
    scratch_[index] = backend.view(arena_, cursor, layout[index]);
    cursor += alignUp(layout[index]);
  }
  if (cursor != total)
    throw std::logic_error("vision scratch arena mismatch");
}

void Vision::encode(CommandGraph &graph, ImageGrid grid,
                    const MetalBuffer &pixels,
                    const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid() || grid.patches() > maximumPatches_) {
    throw std::invalid_argument("image grid exceeds the vision encoder");
  }
  const auto tokens = static_cast<uint32_t>(grid.patches());
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  requireBytes(embeddings, uint64_t{grid.mergedTokens()} * layout.outputHiddenSize * kBf16Bytes,
               "image embedding");

  const uint32_t padded = DenseAttention::paddedKeys(tokens);
  const uint32_t merged = grid.mergedTokens();
  const uint32_t hiddenSize = layout.hiddenSize;
  const float epsilon = static_cast<float>(SPLASH_VISION_NORM_EPSILON);
  const VisionGridParams gridParams{grid.height, grid.width};
  const VisionQkvParams qkvParams{tokens, padded};
  // vision_qkv_prepare's per-head planes of every padded token: queries and
  // keys padded to 80 dimensions, values of 72. The output goes straight to
  // the context rows the projection reads, each head's 72 dimensions after
  // the heads before it.
  const auto plane = [&](Scratch tensor, uint32_t width) {
    return HeadTensor{scratch(tensor), padded * width, width};
  };
  const uint32_t qk = qkDimension(layout);
  const DenseAttentionTensors attention{plane(Scratch::Queries, qk), plane(Scratch::Keys, qk),
                                        plane(Scratch::Values, layout.headDimension),
                                        {scratch(Scratch::Context), layout.headDimension, layout.hiddenSize}};
  const float scale = 1.0F / std::sqrt(static_cast<float>(layout.headDimension));
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &context = scratch(Scratch::Context);

  graph.add("vision_patchify", {pixels, scratch(Scratch::Patches)}, gridParams,
            {tokens, 1, 1});
  // The positions start the residual stream the patch embedding adds to.
  graph.add(towerKernel(layout, "vision_prepare_positions"),
            {model_.positionTable, hidden, scratch(Scratch::RopeCos),
             scratch(Scratch::RopeSin)},
            gridParams, {tokens, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.patchDimension, scratch(Scratch::Patches),
             hidden, tokens, DenseEpilogue::Residual);

  for (const VisionBlock &block : model_.blocks) {
    Normalization::addLayer(graph, hidden, block.norm1, normalized, hiddenSize, tokens, epsilon);
    // Qwen3.5-9B's Q, K and V stay fp32 up to the attention's output
    // (VisionLayout::fp32Attention): its tower turns their bf16 rounding into
    // up to 0.033 relative error of its embeddings from the fp32 reference
    // over five images, 0.027 with them fp32 (a CPU emulation of the
    // engine's roundings). The other towers keep bf16, and their bits.
    const bool fp32 = layout.fp32Attention;
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, tokens,
               fp32 ? DenseEpilogue::Fp32 : DenseEpilogue::None);
    // Padded key tokens are zeroed by the prepare pass so every 128-key tile
    // is finite under the softmax mask.
    graph.add(fp32 ? std::string("vision_qkv_prepare_f32") : towerKernel(layout, "vision_qkv_prepare"),
              {qkv, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin),
               scratch(Scratch::Queries), scratch(Scratch::Keys),
               scratch(Scratch::Values)},
              qkvParams, {padded, 1, 1});
    // Every patch attends every patch of the image.
    DenseAttention::add(graph, attention, layout.heads, layout.headDimension, tokens, scale, fp32);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens, DenseEpilogue::Residual);
    Normalization::addLayer(graph, hidden, block.norm2, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.upProjection, layout.paddedIntermediateSize, hiddenSize, normalized,
               scratch(Scratch::Intermediate), tokens, DenseEpilogue::GeluTanh);
    dense_.add(graph, block.downProjection, hiddenSize, layout.paddedIntermediateSize,
               scratch(Scratch::Intermediate), hidden, tokens, DenseEpilogue::Residual);
  }

  // The merger reads the normalized rows as (merged, 4 x hidden): four consecutive
  // block-major patches form one merged token.
  Normalization::addLayer(graph, hidden, model_.mergerNorm, normalized, hiddenSize, tokens, epsilon);
  dense_.add(graph, model_.mergerUpProjection, layout.mergedHiddenSize, layout.mergedHiddenSize, normalized,
             qkv, merged, DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerDownProjection, layout.outputHiddenSize, layout.mergedHiddenSize, qkv,
             embeddings, merged);
}

} // namespace splash::ops
