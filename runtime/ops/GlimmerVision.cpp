#include "GlimmerVision.hpp"

#include "Checked.hpp"
#include "metal/abi/DenseAttention.h"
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

// A bf16 weight's or embedding's bytes, and a half activation's.
constexpr uint64_t kBf16Bytes = 2;
constexpr FloatOutput kHalf = FloatOutput::Float16;
constexpr uint64_t kFloatBytes = 4;
// A window's side in patches (448 pixels).
constexpr uint32_t kWindow = 32;

// The one tower glimmer_vision.metal is specialized for; its projections'
// sizes are DenseLinear's to check (requireWeights). Its heads of 96 need no
// padding for the dense attention.
constexpr VisionLayout kTower = kGlimmerVisionLayout;
static_assert(kTower.headDimension == 96 && kTower.heads * kTower.headDimension == kTower.hiddenSize &&
                  kTower.mergedHiddenSize == kTower.hiddenSize * kTower.spatialMerge * kTower.spatialMerge &&
                  kTower.headDimension == splash_dense_attention_padded(kTower.headDimension),
              "Glimmer vision kernels' assumptions");

// The rows of each head's query, key and value planes for an image of
// `tokens`: whole key tiles, and one more, which a window's attention reads
// past the image's last row.
uint32_t planeRows(uint32_t tokens) {
  return DenseAttention::paddedKeys(tokens) + SPLASH_DENSE_ATTENTION_KEYS;
}

// Scratch tensor byte sizes for one encoder sized to maximumPatches. The
// projections read whole row tiles, attention whole key tiles; the projector
// reads the normalized rows as (patches / 4, 6144) and writes its hidden rows
// into the q/k/v rows and the intermediate rows, and its output into the
// normalized rows.
std::array<uint64_t, 11> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t mergedRows = DenseLinear::paddedRows(maximumPatches / 4);
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t headRows = uint64_t{layout.heads} * planeRows(maximumPatches);
  return {
      rows * layout.paddedPatchDimension * kBf16Bytes,                                       // Patches
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,                         // RopeCos
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,                         // RopeSin
      rows * hidden * kFloatBytes,                                                           // Hidden
      std::max({rows * hidden, mergedRows * layout.mergedHiddenSize, mergedRows * layout.outputHiddenSize}) *
          kBf16Bytes,                                                                        // Normalized
      std::max(rows * 3 * hidden, mergedRows * layout.projectorHiddenSize) * kBf16Bytes,     // Qkv
      std::max(rows * layout.intermediateSize, mergedRows * layout.projectorHiddenSize) * kBf16Bytes, // Intermediate
      headRows * layout.headDimension * kBf16Bytes,                                          // Queries
      headRows * layout.headDimension * kBf16Bytes,                                          // Keys
      headRows * layout.headDimension * kBf16Bytes,                                          // Values
      rows * hidden * kBf16Bytes,                                                            // Context
  };
}

void requireLayout(const VisionLayout &layout) {
  // glimmer_vision_output norms rows of the 30B text model's width.
  if (layout != visionLayout(VisionTower::Glimmer, layout.outputHiddenSize) || layout.outputHiddenSize != 6656)
    throw std::invalid_argument("Glimmer vision kernels are specialized for its 50-block tower into 6656");
}

// Every weight the kernels read: bf16 [output][input] matrices with a bias
// per output (the patch embedding's and the projector's zero), LayerNorm
// weights and biases, and the learned position of every cell of the grid.
void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth)
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  const uint32_t hidden = layout.hiddenSize, projector = layout.projectorHiddenSize;
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "vision patch embedding");
  requireBytes(model.positionTable,
               uint64_t{layout.positionGridSide} * layout.positionGridSide * hidden * kBf16Bytes,
               "vision position table");
  Normalization::requireLayer(model.inputNorm, hidden, "vision input norm");
  for (const VisionBlock &block : model.blocks) {
    Normalization::requireLayer(block.norm1, hidden, "vision attention norm");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "vision q/k/v");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    Normalization::requireLayer(block.norm2, hidden, "vision MLP norm");
    DenseLinear::requireWeights(block.upProjection, layout.intermediateSize, hidden, "vision up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, layout.intermediateSize, "vision down projection");
  }
  Normalization::requireLayer(model.mergerNorm, hidden, "vision output norm");
  DenseLinear::requireWeights(model.mergerUpProjection, projector, layout.mergedHiddenSize,
                              "vision projector first projection");
  DenseLinear::requireWeights(model.mergerDownProjection, projector, projector, "vision projector second projection");
  DenseLinear::requireWeights(model.mergerOutputProjection, layout.outputHiddenSize, projector,
                              "vision projector output projection");
  if (!(model.outputNormEpsilon > 0.0F))
    throw std::invalid_argument("vision projector output norm needs the text model's epsilon");
}

} // namespace

// Windows in raster order, each band of kWindow patch rows left to right; a
// band's or a row's last window may be narrower (glimmer_patch_position).
std::vector<GlimmerVision::Window> GlimmerVision::windows(ImageGrid grid) {
  std::vector<Window> out;
  uint32_t first = 0;
  for (uint32_t top = 0; top < grid.height; top += kWindow) {
    const uint32_t bandHeight = std::min(kWindow, grid.height - top);
    for (uint32_t left = 0; left < grid.width; left += kWindow) {
      const uint32_t count = bandHeight * std::min(kWindow, grid.width - left);
      out.push_back({first, count});
      first += count;
    }
  }
  return out;
}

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
    : backend_(backend), model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()) {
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
  const uint32_t rows = planeRows(tokens);
  const uint32_t merged = grid.mergedTokens();
  const uint32_t hiddenSize = layout.hiddenSize, width = layout.headDimension;
  const float epsilon = static_cast<float>(SPLASH_GLIMMER_VISION_NORM_EPSILON);
  const VisionGridParams gridParams{grid.height, grid.width};
  const VisionQkvParams qkvParams{tokens, rows};
  const float scale = 1.0F / std::sqrt(static_cast<float>(width));
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &intermediate = scratch(Scratch::Intermediate);
  const MetalBuffer &context = scratch(Scratch::Context);

  // glimmer_vision_qkv_prepare's per-head planes of `rows` rows of 96; the
  // output goes straight to the context rows the projection reads, each
  // head's 96 dimensions after the heads before it. A window's tensors are
  // views from its first row: its attention reads its own rows and, past
  // them to whole tiles, the next window's, finite, under the softmax mask.
  const auto tensors = [&](uint32_t first) {
    const auto plane = [&](Scratch tensor) {
      const MetalBuffer &buffer = scratch(tensor);
      const uint64_t offset = uint64_t{first} * width * kBf16Bytes;
      return HeadTensor{first ? backend_.view(buffer, offset, buffer.sizeBytes() - offset) : buffer, rows * width,
                        width};
    };
    const uint64_t offset = uint64_t{first} * hiddenSize * kBf16Bytes;
    return DenseAttentionTensors{
        plane(Scratch::Queries), plane(Scratch::Keys), plane(Scratch::Values),
        {first ? backend_.view(context, offset, context.sizeBytes() - offset) : context, width, hiddenSize}};
  };
  const DenseAttentionTensors whole = tensors(0);
  std::vector<std::pair<DenseAttentionTensors, uint32_t>> windowed;
  for (const Window &window : windows(grid))
    windowed.emplace_back(tensors(window.first), window.count);

  graph.add("glimmer_vision_patchify", {pixels, scratch(Scratch::Patches)}, gridParams, {tokens, 1, 1});
  // The positions start the rows the patch embedding (no bias) adds to; the
  // LayerNorm after it starts the residual stream.
  graph.add("glimmer_vision_prepare_positions",
            {model_.positionTable, hidden, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)}, gridParams,
            {tokens, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches), hidden,
             tokens, DenseEpilogue::Residual, kHalf);
  Normalization::addLayer(graph, hidden, model_.inputNorm, hidden, hiddenSize, tokens, epsilon, FloatOutput::Float32);

  for (uint32_t index = 0; index < model_.blocks.size(); ++index) {
    const VisionBlock &block = model_.blocks[index];
    Normalization::addLayer(graph, hidden, block.norm1, normalized, hiddenSize, tokens, epsilon, kHalf);
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, tokens, DenseEpilogue::None, kHalf);
    graph.add("glimmer_vision_qkv_prepare",
              {qkv, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin), scratch(Scratch::Queries),
               scratch(Scratch::Keys), scratch(Scratch::Values)},
              qkvParams, {rows, 1, 1});
    if (fullAttention(index)) {
      DenseAttention::add(graph, whole, layout.heads, width, tokens, scale, kHalf);
    } else {
      for (const auto &[attention, count] : windowed)
        DenseAttention::add(graph, attention, layout.heads, width, count, scale, kHalf);
    }
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens, DenseEpilogue::Residual,
               kHalf);
    Normalization::addLayer(graph, hidden, block.norm2, normalized, hiddenSize, tokens, epsilon, kHalf);
    dense_.add(graph, block.upProjection, layout.intermediateSize, hiddenSize, normalized, intermediate, tokens,
               DenseEpilogue::GeluErf, kHalf);
    dense_.add(graph, block.downProjection, hiddenSize, layout.intermediateSize, intermediate, hidden, tokens,
               DenseEpilogue::Residual, kHalf);
  }

  // The projector reads the normalized rows as (merged, 6144): four
  // consecutive block-major patches form one merged token, its first
  // matrix's columns permuted at load to take them so.
  Normalization::addLayer(graph, hidden, model_.mergerNorm, normalized, hiddenSize, tokens, epsilon, kHalf);
  dense_.add(graph, model_.mergerUpProjection, layout.projectorHiddenSize, layout.mergedHiddenSize, normalized, qkv,
             merged, DenseEpilogue::GeluErf, kHalf);
  dense_.add(graph, model_.mergerDownProjection, layout.projectorHiddenSize, layout.projectorHiddenSize, qkv,
             intermediate, merged, DenseEpilogue::GeluErf, kHalf);
  dense_.add(graph, model_.mergerOutputProjection, layout.outputHiddenSize, layout.projectorHiddenSize, intermediate,
             normalized, merged, DenseEpilogue::None, kHalf);
  const GlimmerVisionOutputParams outputParams{grid.height, grid.width, model_.outputNormEpsilon, 0};
  graph.add("glimmer_vision_output", {normalized, embeddings}, outputParams, {merged, 1, 1});
}

} // namespace splash::ops
