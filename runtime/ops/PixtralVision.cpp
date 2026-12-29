#include "PixtralVision.hpp"

#include "metal/abi/DenseAttention.h"
#include "metal/abi/ExecutionGeometry.h"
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

// The tower pixtral_vision.metal is specialized for.
constexpr VisionLayout kTower = kPixtralVisionLayout;
static_assert(kTower.heads * kTower.headDimension == kTower.hiddenSize &&
                  kTower.headDimension == splash_dense_attention_padded(kTower.headDimension) &&
                  kTower.mergedHiddenSize == kTower.hiddenSize * kTower.spatialMerge * kTower.spatialMerge,
              "Pixtral vision kernels' assumptions");
// The MLP runs over the rows in runs of this many, which keeps its wide scratch small.
constexpr uint32_t kMlpRows = 4096;
static_assert(kMlpRows % 64 == 0, "an MLP run starts on a whole row tile");

// Attention reads whole key tiles of the q|k|v rows, projections whole row tiles.
std::array<uint64_t, 6> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t keyRows = DenseAttention::paddedKeys(maximumPatches);
  const uint64_t mergedRows = DenseLinear::paddedRows(maximumPatches / 4);
  const uint64_t hidden = layout.hiddenSize;
  return {
      std::max(rows * hidden, mergedRows * layout.mergedHiddenSize) * kBf16Bytes,           // Context
      uint64_t{maximumPatches} / 2 * layout.headDimension * kFloatBytes,                    // RopeTable
      rows * hidden * kFloatBytes,                                                          // Hidden
      rows * hidden * kBf16Bytes,                                                           // Normalized
      std::max(keyRows * 3 * hidden, mergedRows * layout.outputHiddenSize) * kBf16Bytes,    // Qkv
      std::min<uint64_t>(rows, kMlpRows) * layout.intermediateSize * kBf16Bytes,            // Intermediate
  };
}

void requireLayout(const VisionLayout &layout) {
  if (layout.tower != VisionTower::Pixtral || !kernelsTake(layout))
    throw std::invalid_argument("Pixtral vision kernels are specialized for its 30-block tower");
}

NormWeights rms(const LayerNormWeights &norm) { return {norm.weight, false, SPLASH_RMS_EPSILON_E5}; }

void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth)
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  const uint32_t hidden = layout.hiddenSize, wide = layout.intermediateSize;
  const auto requireNorm = [&](const LayerNormWeights &norm, const char *name) {
    requireBytes(norm.weight, rms(norm).bytes(hidden), name);
  };
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "vision patch embedding");
  requireNorm(model.inputNorm, "vision input norm");
  for (const VisionBlock &block : model.blocks) {
    requireNorm(block.norm1, "vision attention norm");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "vision q/k/v");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    requireNorm(block.norm2, "vision MLP norm");
    DenseLinear::requireWeights(block.gateProjection, wide, hidden, "vision gate projection");
    DenseLinear::requireWeights(block.upProjection, wide, hidden, "vision up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, wide, "vision down projection");
  }
  requireNorm(model.mergerNorm, "vision merger norm");
  DenseLinear::requireWeights(model.mergerUpProjection, layout.projectorHiddenSize, layout.mergedHiddenSize,
                              "vision patch merger");
  DenseLinear::requireWeights(model.mergerHiddenProjection, layout.outputHiddenSize, layout.projectorHiddenSize,
                              "vision projector fc1");
  DenseLinear::requireWeights(model.mergerDownProjection, layout.outputHiddenSize, layout.outputHiddenSize,
                              "vision projector fc2");
}

} // namespace

uint64_t PixtralVision::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  requireLayout(layout);
  requireEncoderPatches(maximumPatches);
  static_assert(std::tuple_size_v<decltype(scratchLayout(layout, maximumPatches))> ==
                static_cast<size_t>(Scratch::Count));
  return ScratchArena::bytes(scratchLayout(layout, maximumPatches));
}

// The arena's padding rows stay finite: only finite rows are written over them.
PixtralVision::PixtralVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches)
    : model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()),
      attention_(backend.capabilities()) {
  // Check the layout and sizes before the weights.
  static_cast<void>(scratchBytes(model.layout, maximumPatches));
  requireWeights(model);
  arena_ = ScratchArena(backend, scratchLayout(model.layout, maximumPatches));
}

void PixtralVision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                           const MetalBuffer &embeddings, EncoderBlocks blocks) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid() || grid.patches() > maximumPatches_)
    throw std::invalid_argument("image grid exceeds the vision encoder");
  if (grid.frames != 1)
    throw std::invalid_argument("Pixtral's vision encoder takes images of one frame");
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  requireBytes(embeddings, uint64_t{grid.mergedTokens()} * layout.outputHiddenSize * kBf16Bytes, "image embedding");

  const auto tokens = static_cast<uint32_t>(grid.patches());
  const uint32_t merged = grid.mergedTokens();
  const uint32_t hiddenSize = layout.hiddenSize, head = layout.headDimension, wide = layout.intermediateSize;
  const uint32_t projector = layout.projectorHiddenSize, output = layout.outputHiddenSize;
  const float scale = 1.0F / std::sqrt(static_cast<float>(head));
  const VisionGridParams gridParams{grid.height, grid.width};
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &context = scratch(Scratch::Context);
  const MetalBuffer &intermediate = scratch(Scratch::Intermediate);
  const auto normalize = [&](const LayerNormWeights &norm, const NormRows &rows) {
    Normalization::addRms(graph, {hidden, FloatOutput::Float32}, rms(norm), rows, hiddenSize, tokens);
  };
  const auto part = [&](uint32_t index) {
    return HeadTensor{qkv.from(uint64_t{index} * hiddenSize * kBf16Bytes), head, 3 * hiddenSize};
  };
  const DenseAttentionTensors attention{part(0), part(1), part(2), {context, head, hiddenSize}};

  if (!blocks.first) {
    graph.add("pixtral_vision_patchify", {pixels, context, hidden}, gridParams, {tokens, 1, 1});
    graph.add("pixtral_vision_rope_table", {scratch(Scratch::RopeTable)}, {std::max(grid.height, grid.width), 1, 1});
    dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, context, hidden, tokens,
               DenseEpilogue::Residual);
    normalize(model_.inputNorm, {hidden, FloatOutput::Float32});
  }

  for (uint32_t index = blocks.first; index < blocks.end; ++index) {
    const VisionBlock &block = model_.blocks[index];
    normalize(block.norm1, normalized);
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, tokens);
    graph.add("pixtral_vision_rope", {qkv, scratch(Scratch::RopeTable)}, gridParams, {tokens, 1, 1});
    attention_.add(graph, attention, layout.heads, head, tokens, scale);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens, DenseEpilogue::Residual);
    normalize(block.norm2, normalized);
    for (uint32_t first = 0; first < tokens; first += kMlpRows) {
      const uint32_t rows = std::min(kMlpRows, tokens - first);
      const MetalBuffer input = normalized.from(uint64_t{first} * hiddenSize * kBf16Bytes);
      dense_.add(graph, block.gateProjection, wide, hiddenSize, input, intermediate, rows);
      dense_.add(graph, block.upProjection, wide, hiddenSize, input, intermediate, rows, DenseEpilogue::SiluGated);
      dense_.add(graph, block.downProjection, hiddenSize, wide, intermediate,
                 hidden.from(uint64_t{first} * hiddenSize * kFloatBytes), rows, DenseEpilogue::Residual);
    }
  }

  if (blocks.end < layout.depth)
    return;
  normalize(model_.mergerNorm, normalized);
  graph.add("pixtral_vision_merge", {normalized, context}, {merged, 1, 1});
  dense_.add(graph, model_.mergerUpProjection, projector, layout.mergedHiddenSize, context, normalized, merged);
  dense_.add(graph, model_.mergerHiddenProjection, output, projector, normalized, qkv, merged,
             DenseEpilogue::GeluTanh);
  dense_.add(graph, model_.mergerDownProjection, output, output, qkv, embeddings, merged);
}

} // namespace splash::ops
