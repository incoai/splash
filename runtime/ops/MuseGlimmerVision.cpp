#include "MuseGlimmerVision.hpp"

#include "Checked.hpp"
#include "metal/abi/DenseAttention.h"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

constexpr uint64_t kBf16Bytes = 2;
constexpr uint64_t kFloatBytes = 4;

// The tower muse_glimmer_vision.metal is specialized for: its widths, heads,
// patches and position grid; its depth and its projector's width are its
// weights' (requireLayout), as its projections' sizes are DenseLinear's to
// check (requireWeights). Its heads of 96 need no padding for the dense
// attention.
constexpr VisionLayout kTower = kMuseGlimmerVisionLayout;
static_assert(kTower.heads * kTower.headDimension == kTower.hiddenSize &&
                  kTower.headDimension == splash_dense_attention_padded(kTower.headDimension) &&
                  kTower.mergedHiddenSize == kTower.hiddenSize * kTower.spatialMerge * kTower.spatialMerge,
              "Muse Glimmer vision kernels' assumptions");
// A window's side in patches, the position table's (the reference's
// window_size over the patch), and the blocks that attend the whole image
// instead: every fourth and the last (its configuration's layer_types).
constexpr uint32_t kWindowSide = kTower.positionGridSide;
constexpr bool attendsWhole(uint32_t block, uint32_t depth) { return (block + 1) % 4 == 0 || block == depth - 1; }
// The MLP runs over the rows in runs of this many, so its 8960-wide rows
// take a quarter of the largest image's (DenseLinear computes a row the same
// in a projection of any rows).
constexpr uint32_t kMlpRows = 4096;
static_assert(kMlpRows % 64 == 0, "an MLP run starts on a whole row tile");

// Scratch tensor byte sizes for one encoder sized to maximumPatches. The
// projections read whole row tiles; the q|k and v rows hold a key tile past
// them, which a last window's attention reads from its first row (masked);
// the merger reads its input as (patches / 4, 6144). A tensor shares its
// space with one whose use ends before its own begins: the attention's
// output rows the patches', and after the blocks the projector's rows the
// v rows' and the MLP's.
std::array<uint64_t, 8> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t keyRows = rows + DenseAttention::paddedKeys(1);
  const uint64_t mergedRows = DenseLinear::paddedRows(maximumPatches / 4);
  const uint64_t mlpRows = std::min<uint64_t>(rows, kMlpRows);
  const uint64_t hidden = layout.hiddenSize;
  return {
      rows * std::max<uint64_t>(layout.paddedPatchDimension, hidden) * kBf16Bytes, // Patches
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,              // RopeCos
      uint64_t{maximumPatches} * layout.headDimension * kFloatBytes,              // RopeSin
      rows * hidden * kFloatBytes,                                                // Hidden
      rows * hidden * kBf16Bytes,                                                 // Normalized
      keyRows * 2 * hidden * kBf16Bytes,                                          // QueryKey
      std::max(keyRows * hidden, mergedRows * layout.projectorHiddenSize) * kBf16Bytes, // Values
      std::max({mlpRows * layout.intermediateSize, mergedRows * layout.mergedHiddenSize,
                mergedRows * layout.projectorHiddenSize}) *
          kBf16Bytes, // Intermediate
  };
}

// The release's tower, or one of other blocks or another projector width
// (a test's smaller tower: muse_glimmer_image_rows_test.mm), its widths, heads,
// patches and grid the kernels'.
void requireLayout(const VisionLayout &layout) {
  VisionLayout kernels = layout;
  kernels.depth = kTower.depth;
  kernels.projectorHiddenSize = kTower.projectorHiddenSize;
  if (kernels != visionLayout(VisionTower::MuseGlimmer, layout.outputHiddenSize) || !layout.outputHiddenSize ||
      !layout.depth || !layout.projectorHiddenSize)
    throw std::invalid_argument("Muse Glimmer vision kernels are specialized for its tower's widths");
}

// Every weight the kernels read: bf16 [output][input] matrices, or Q4_1 and
// Q8_0 planes of them (the blocks'), with a bias per output (the patch
// embedding's and the projector's zero), LayerNorm weights and biases, and
// the learned position of every cell of the grid.
void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  if (model.blocks.size() != layout.depth)
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  const uint32_t hidden = layout.hiddenSize, merged = layout.mergedHiddenSize;
  const uint32_t projector = layout.projectorHiddenSize;
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "vision patch embedding");
  requireBytes(model.positionTable,
               uint64_t{layout.positionGridSide} * layout.positionGridSide * hidden * kBf16Bytes,
               "vision position table");
  Normalization::requireLayer(model.inputNorm, hidden, "vision input norm");
  for (const VisionBlock &block : model.blocks) {
    Normalization::requireLayer(block.norm1, hidden, "vision attention norm");
    DenseLinear::requireWeights(block.qkv, 2 * hidden, hidden, "vision q/k");
    DenseLinear::requireWeights(block.values, hidden, hidden, "vision v");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    Normalization::requireLayer(block.norm2, hidden, "vision MLP norm");
    DenseLinear::requireWeights(block.upProjection, layout.intermediateSize, hidden, "vision up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, layout.intermediateSize, "vision down projection");
  }
  Normalization::requireLayer(model.mergerNorm, hidden, "vision output norm");
  DenseLinear::requireWeights(model.mergerUpProjection, projector, merged, "vision projector fc1");
  DenseLinear::requireWeights(model.mergerHiddenProjection, projector, projector,
                              "vision projector fc2");
  DenseLinear::requireWeights(model.mergerDownProjection, layout.outputHiddenSize, projector,
                              "vision projection");
}

} // namespace

uint64_t MuseGlimmerVision::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  requireLayout(layout);
  requireEncoderPatches(maximumPatches);
  // A tensor of each Scratch, in their order.
  static_assert(std::tuple_size_v<decltype(scratchLayout(layout, maximumPatches))> ==
                static_cast<size_t>(Scratch::Count));
  return ScratchArena::bytes(scratchLayout(layout, maximumPatches));
}

// The arena's padding rows stay finite: only finite rows are written over
// them.
MuseGlimmerVision::MuseGlimmerVision(metal::MetalBackend &backend, const VisionWeights &model,
                                     uint32_t maximumPatches)
    : backend_(backend), model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()) {
  // Its layout, patches and scratch's size first, then its weights.
  static_cast<void>(scratchBytes(model.layout, maximumPatches));
  requireWeights(model);
  arena_ = ScratchArena(backend, scratchLayout(model.layout, maximumPatches));
}

void MuseGlimmerVision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                               const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid() || grid.patches() > maximumPatches_)
    throw std::invalid_argument("image grid exceeds the vision encoder");
  // An image, or a video's group of two frames pooled by its tower's pool.
  if (grid.frames != 1 && (grid.frames != 2 || grid.pool != layout.videoPool))
    throw std::invalid_argument("Muse Glimmer's vision encoder takes an image or a video's group of two frames");
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  requireBytes(embeddings, uint64_t{grid.mergedTokens()} * layout.outputHiddenSize * kBf16Bytes, "image embedding");

  const auto tokens = static_cast<uint32_t>(grid.patches());
  const uint32_t merged = grid.mergedTokens();
  const uint32_t hiddenSize = layout.hiddenSize, heads = layout.heads, head = layout.headDimension;
  const uint32_t projector = layout.projectorHiddenSize;
  const float epsilon = static_cast<float>(SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON);
  const float scale = 1.0F / std::sqrt(static_cast<float>(head));
  const VisionGridParams gridParams{grid.height, grid.width};
  const MuseGlimmerGridParams frameParams{grid.height, grid.width, grid.frames, grid.pool};
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &queryKey = scratch(Scratch::QueryKey);
  const MetalBuffer &values = scratch(Scratch::Values);
  const MetalBuffer &context = scratch(Scratch::Patches);
  const MetalBuffer &intermediate = scratch(Scratch::Intermediate);
  // `buffer` from row `row` of `width` values of `bytes` each on.
  const auto from = [&](const MetalBuffer &buffer, uint64_t row, uint64_t width, uint64_t bytes) {
    const uint64_t offset = row * width * bytes;
    return backend_.view(buffer, offset, buffer.sizeBytes() - offset);
  };

  // The attention of a run of rows, over its own keys alone: its queries,
  // keys and values are the q|k and v rows from its first on (the keys after
  // q's 1536 values), its output the context rows, each head's 96 values
  // after the heads before it.
  struct Run {
    DenseAttentionTensors tensors;
    uint32_t rows;
  };
  const auto run = [&](uint32_t first, uint32_t rows) {
    return Run{{{from(queryKey, first, 2 * hiddenSize, kBf16Bytes), head, 2 * hiddenSize},
                {from(queryKey, 2 * uint64_t{first} + 1, hiddenSize, kBf16Bytes), head, 2 * hiddenSize},
                {from(values, first, hiddenSize, kBf16Bytes), head, hiddenSize},
                {from(context, first, hiddenSize, kBf16Bytes), head, hiddenSize}},
               rows};
  };
  // The whole image's, and each window's: windows row-major, each one run of
  // rows (the kernels' window order).
  const std::vector<Run> whole{run(0, tokens)};
  std::vector<Run> windows;
  for (uint32_t top = 0, first = 0; top < grid.height; top += kWindowSide)
    for (uint32_t left = 0; left < grid.width; left += kWindowSide) {
      const uint32_t rows = std::min(kWindowSide, grid.height - top) * std::min(kWindowSide, grid.width - left);
      windows.push_back(run(first, rows));
      first += rows;
    }

  graph.add("muse_glimmer_vision_patchify", {pixels, scratch(Scratch::Patches)}, frameParams, {tokens, 1, 1});
  // The positions start the rows the patch embedding (it has no bias) adds
  // to; the LayerNorm after it starts the residual stream.
  graph.add("muse_glimmer_vision_prepare_positions",
            {model_.positionTable, hidden, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)}, gridParams,
            {tokens, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches), hidden,
             tokens, DenseEpilogue::Residual);
  Normalization::addLayer(graph, hidden, model_.inputNorm, hidden, hiddenSize, tokens, epsilon, FloatOutput::Float32);

  for (uint32_t index = 0; index < layout.depth; ++index) {
    const VisionBlock &block = model_.blocks[index];
    Normalization::addLayer(graph, hidden, block.norm1, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.qkv, 2 * hiddenSize, hiddenSize, normalized, queryKey, tokens);
    dense_.add(graph, block.values, hiddenSize, hiddenSize, normalized, values, tokens);
    graph.add("muse_glimmer_vision_rope", {queryKey, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)},
              {tokens, 1, 1});
    for (const Run &attention : attendsWhole(index, layout.depth) ? whole : windows)
      DenseAttention::add(graph, attention.tensors, heads, head, attention.rows, scale);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens, DenseEpilogue::Residual);
    Normalization::addLayer(graph, hidden, block.norm2, normalized, hiddenSize, tokens, epsilon);
    for (uint32_t first = 0; first < tokens; first += kMlpRows) {
      const uint32_t rows = std::min(kMlpRows, tokens - first);
      dense_.add(graph, block.upProjection, layout.intermediateSize, hiddenSize,
                 from(normalized, first, hiddenSize, kBf16Bytes), intermediate, rows, DenseEpilogue::GeluErf);
      dense_.add(graph, block.downProjection, hiddenSize, layout.intermediateSize, intermediate,
                 from(hidden, first, hiddenSize, kFloatBytes), rows, DenseEpilogue::Residual);
    }
  }

  // The merger's input rows in the merged grid's raster order (a video
  // group's of its pooled grid), then the projector: its first rows where
  // the v rows were, its second where the merger's input was.
  Normalization::addLayer(graph, hidden, model_.mergerNorm, normalized, hiddenSize, tokens, epsilon);
  graph.add("muse_glimmer_vision_merge", {normalized, intermediate}, frameParams, {merged, 1, 1});
  dense_.add(graph, model_.mergerUpProjection, projector, layout.mergedHiddenSize, intermediate, values,
             merged, DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerHiddenProjection, projector, projector, values, intermediate, merged,
             DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerDownProjection, layout.outputHiddenSize, projector, intermediate, embeddings,
             merged);
}

} // namespace splash::ops
