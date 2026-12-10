#include "GlimmerVision.hpp"

#include "Checked.hpp"
#include "metal/abi/GlimmerVision.h"
#include "ops/BufferExtent.hpp"
#include "ops/Normalization.hpp"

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

// The row tile glimmer_vision_prepare_positions writes whole, and the key
// tile its attention reads whole.
constexpr uint32_t kPositionRowTile = 64;
constexpr uint32_t kKeyTile = 128;
constexpr uint64_t kBf16Bytes = 2;
constexpr uint64_t kFloatBytes = 4;

// The one Glimmer tower the kernels are specialized for, of any language
// width.
constexpr VisionLayout kTower = kMuseGlimmerVisionLayout;
static_assert(kTower.hiddenSize % DenseLinear::kOutputMultiple == 0 &&
                  kTower.paddedPatchDimension % DenseLinear::kInputMultiple == 0 &&
                  kTower.paddedIntermediateSize % DenseLinear::kOutputMultiple == 0 &&
                  kTower.mergedHiddenSize % DenseLinear::kInputMultiple == 0 &&
                  kTower.projectorHiddenSize % DenseLinear::kOutputMultiple == 0 &&
                  kTower.headDimension % 16 == 0 && kTower.heads * kTower.headDimension == kTower.hiddenSize,
              "Glimmer vision kernels' tile assumptions");

uint32_t roundUp(uint32_t value, uint32_t multiple) noexcept { return (value + multiple - 1) / multiple * multiple; }

// The projections (DenseLinear) read whole row tiles of the patch rows and of
// the merged rows, attention reads whole 128-key tiles, the adapter reads
// the normalized rows as merged rows of 6144 and its outputs land in the QKV
// and intermediate scratch, and the projection's fp32 rows in the hidden
// rows' (the residual stream is done by then). The attention's per-head
// output rows, which its gather reads into the context rows, take the
// intermediate scratch, free until the MLP.
std::array<uint64_t, 11> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t padded = roundUp(maximumPatches, kKeyTile);
  const uint64_t merged = DenseLinear::paddedRows(maximumPatches / 4);
  const uint64_t hidden = layout.hiddenSize, adapter = layout.projectorHiddenSize;
  const uint64_t headRows = uint64_t{layout.heads} * padded * layout.headDimension;
  return {
      rows * layout.paddedPatchDimension * kBf16Bytes,                                           // Patches
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,                             // RopeCos
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,                             // RopeSin
      std::max(rows * hidden, merged * layout.outputHiddenSize) * kFloatBytes,                   // Hidden
      std::max(rows * hidden, merged * layout.mergedHiddenSize) * kBf16Bytes,                    // Normalized
      std::max(rows * 3 * hidden, merged * adapter) * kBf16Bytes,                                // Qkv
      std::max({rows * layout.paddedIntermediateSize, merged * adapter, headRows}) * kBf16Bytes, // Intermediate
      headRows * kBf16Bytes,                                                                     // Queries
      headRows * kBf16Bytes,                                                                     // Keys
      headRows * kBf16Bytes,                                                                     // Values
      rows * hidden * kBf16Bytes,                                                                // Context
  };
}

// The kernels do not depend on the depth, which a test may make smaller.
void requireLayout(const VisionLayout &layout) {
  VisionLayout tower = layout;
  tower.outputHiddenSize = kTower.outputHiddenSize;
  tower.depth = kTower.depth;
  if (tower != kTower || !layout.depth || !layout.outputHiddenSize ||
      layout.outputHiddenSize % DenseLinear::kOutputMultiple)
    throw std::invalid_argument("vision kernels are specialized for Muse Glimmer's 50-block tower");
}

// Every weight the kernels read: bf16 [output][input] matrices with a bias
// per output (zero where the checkpoint has none), LayerNorm weights and
// biases, and the learned position of every cell of the grid.
void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth)
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  const uint32_t hidden = layout.hiddenSize, adapter = layout.projectorHiddenSize;
  const auto requireNorm = [&](const LayerNormWeights &norm, const std::string &name) {
    Normalization::requireLayer(norm, hidden, name);
  };
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "vision patch embedding");
  requireBytes(model.positionTable, uint64_t{layout.positionGridSide} * layout.positionGridSide * hidden * kBf16Bytes,
               "vision position table");
  requireNorm(model.inputNorm, "vision input norm");
  for (const VisionBlock &block : model.blocks) {
    requireNorm(block.norm1, "vision attention norm");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "vision q/k/v");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    requireNorm(block.norm2, "vision MLP norm");
    DenseLinear::requireWeights(block.upProjection, layout.paddedIntermediateSize, hidden, "vision up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, layout.paddedIntermediateSize, "vision down projection");
  }
  requireNorm(model.mergerNorm, "vision merger norm");
  DenseLinear::requireWeights(model.mergerUpProjection, adapter, layout.mergedHiddenSize,
                              "vision adapter up projection");
  DenseLinear::requireWeights(model.mergerDownProjection, adapter, adapter, "vision adapter down projection");
  DenseLinear::requireWeights(model.outputProjection, layout.outputHiddenSize, adapter, "vision output projection");
}

} // namespace

uint64_t GlimmerVision::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  requireLayout(layout);
  if (!maximumPatches || maximumPatches % 4)
    throw std::invalid_argument("vision scratch must cover a positive multiple of four patches");
  uint64_t total = 0;
  for (uint64_t bytes : scratchLayout(layout, maximumPatches)) {
    const uint64_t aligned = alignUp(bytes);
    if (aligned > std::numeric_limits<uint64_t>::max() - total)
      throw std::overflow_error("vision scratch byte count overflows");
    total += aligned;
  }
  return total;
}

GlimmerVision::GlimmerVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches)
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

void GlimmerVision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                           const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid() || grid.patches() > maximumPatches_)
    throw std::invalid_argument("image grid exceeds the vision encoder");
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  requireBytes(embeddings, uint64_t{grid.mergedTokens()} * layout.outputHiddenSize * kBf16Bytes, "image embedding");

  const auto tokens = static_cast<uint32_t>(grid.patches());
  const uint32_t padded = roundUp(tokens, kKeyTile);
  const uint32_t merged = grid.mergedTokens();
  const uint32_t hiddenSize = layout.hiddenSize, adapter = layout.projectorHiddenSize;
  const GlimmerVisionGridParams gridParams{grid.height, grid.width, tokens, padded};
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &intermediate = scratch(Scratch::Intermediate);
  const MetalBuffer &context = scratch(Scratch::Context);
  // The residual stream's LayerNorms: into bf16 rows for a projection, or
  // fp32 in place for the tower's input norm.
  const auto layerNorm = [&](FloatOutput output, const LayerNormWeights &norm, const MetalBuffer &rows) {
    Normalization::addLayer(graph, hidden, norm, rows, hiddenSize, tokens,
                            float(SPLASH_GLIMMER_VISION_NORM_EPSILON), output);
  };

  graph.add("glimmer_vision_patchify", {pixels, scratch(Scratch::Patches)}, gridParams, {tokens, 1, 1});
  // The positions start the residual stream the patch embedding adds to.
  graph.add("glimmer_vision_prepare_positions",
            {model_.positionTable, hidden, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)}, gridParams,
            {roundUp(tokens, kPositionRowTile), 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches), hidden,
             tokens, DenseEpilogue::Residual);
  layerNorm(FloatOutput::Float32, model_.inputNorm, hidden);

  for (uint32_t index = 0; index < layout.depth; ++index) {
    const VisionBlock &block = model_.blocks[index];
    layerNorm(FloatOutput::BFloat16, block.norm1, normalized);
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, tokens);
    graph.add("glimmer_vision_qkv_prepare",
              {qkv, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin), scratch(Scratch::Queries),
               scratch(Scratch::Keys), scratch(Scratch::Values)},
              gridParams, {padded, 1, 1});
    graph.add("glimmer_vision_attention",
              {scratch(Scratch::Queries), scratch(Scratch::Keys), scratch(Scratch::Values), intermediate},
              GlimmerVisionAttentionParams{gridParams, 1.0F / std::sqrt(static_cast<float>(layout.headDimension)),
                                           fullAttention(index, layout.depth) ? 0u : 1u},
              {(tokens + SPLASH_GLIMMER_VISION_ATTENTION_ROWS - 1) / SPLASH_GLIMMER_VISION_ATTENTION_ROWS,
               layout.heads, 1},
              {SPLASH_GLIMMER_VISION_ATTENTION_THREADS, 1, 1});
    graph.add("glimmer_vision_attention_gather", {intermediate, context}, gridParams, {tokens, 1, 1});
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens, DenseEpilogue::Residual);
    layerNorm(FloatOutput::BFloat16, block.norm2, normalized);
    dense_.add(graph, block.upProjection, layout.paddedIntermediateSize, hiddenSize, normalized, intermediate, tokens,
               DenseEpilogue::GeluErf);
    dense_.add(graph, block.downProjection, hiddenSize, layout.paddedIntermediateSize, intermediate, hidden, tokens,
               DenseEpilogue::Residual);
  }

  // The adapter reads the normalized rows as (merged, 6144), the four
  // consecutive patches of a merged token in its window-major order; the
  // output kernel puts the merged tokens in raster order and norms them.
  layerNorm(FloatOutput::BFloat16, model_.mergerNorm, normalized);
  dense_.add(graph, model_.mergerUpProjection, adapter, layout.mergedHiddenSize, normalized, qkv, merged,
             DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerDownProjection, adapter, adapter, qkv, intermediate, merged,
             DenseEpilogue::GeluErf);
  dense_.add(graph, model_.outputProjection, layout.outputHiddenSize, adapter, intermediate, hidden, merged,
             DenseEpilogue::Float32);
  graph.add("glimmer_vision_output", {hidden, embeddings},
            GlimmerVisionOutputParams{gridParams, layout.outputHiddenSize}, {merged, 1, 1});
}

} // namespace splash::ops
