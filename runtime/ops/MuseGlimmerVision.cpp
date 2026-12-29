#include "MuseGlimmerVision.hpp"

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

// The tower muse_glimmer_vision.metal is specialized for. Its depth and its projector's width are its weights' to set.
constexpr VisionLayout kTower = kMuseGlimmerVisionLayout;
static_assert(kTower.heads * kTower.headDimension == kTower.hiddenSize &&
                  kTower.headDimension == splash_dense_attention_padded(kTower.headDimension) &&
                  kTower.mergedHiddenSize == kTower.hiddenSize * kTower.spatialMerge * kTower.spatialMerge,
              "Muse Glimmer vision kernels' assumptions");
// A window's side in patches. A block attends each window or the whole image.
constexpr uint32_t kWindowSide = kTower.positionGridSide;
// The MLP runs over the rows in runs of this many, which keeps its wide scratch small.
constexpr uint32_t kMlpRows = 4096;
static_assert(kMlpRows % 64 == 0, "an MLP run starts on a whole row tile");

// A last window's attention reads a key tile past the q|k and v rows. Tensors share space only where one's use ends
// before the other's begins.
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

void requireLayout(const VisionLayout &layout) {
  if (layout.tower != VisionTower::MuseGlimmer || !kernelsTake(layout))
    throw std::invalid_argument("Muse Glimmer vision kernels are specialized for its tower's widths");
}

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
  static_assert(std::tuple_size_v<decltype(scratchLayout(layout, maximumPatches))> ==
                static_cast<size_t>(Scratch::Count));
  return ScratchArena::bytes(scratchLayout(layout, maximumPatches));
}

// The arena's padding rows stay finite: only finite rows are written over them.
MuseGlimmerVision::MuseGlimmerVision(metal::MetalBackend &backend, const VisionWeights &model,
                                     uint32_t maximumPatches)
    // Load both initial blocks before encoding. Thereafter the CPU loads the block after next into the slot just freed
    // by the GPU.
    : opened_((static_cast<void>(scratchBytes(model.layout, maximumPatches)),
               model.stream ? model.stream->open(backend) : VisionStream::Opened{})),
      streamedBytes_(model.stream ? model.stream->bytes() : 0), model_(model.stream ? opened_.weights : model),
      maximumPatches_(maximumPatches), dense_(backend.capabilities()), attention_(backend.capabilities()) {
  requireWeights(model_);
  if (model.stream && (!opened_.load || model_.layout != model.layout))
    throw std::invalid_argument("a vision tower's stream opened another tower");
  arena_ = ScratchArena(backend, scratchLayout(model.layout, maximumPatches));
}

void MuseGlimmerVision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                               const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.valid() || grid.patches() > maximumPatches_)
    throw std::invalid_argument("image grid exceeds the vision encoder");
  // An image, or a video's group of two frames pooled by its tower's pool.
  if (grid.frames != 1 && (grid.frames != kVideoGroupFrames || grid.pool != layout.videoPool))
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
  const auto from = [](const MetalBuffer &buffer, uint64_t row, uint64_t width, uint64_t bytes) {
    return buffer.from(row * width * bytes);
  };

  // The attention of a run of rows over its own keys alone, which lie after q's values in a q|k row.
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
  // Windows lie row-major, each one run of rows, as the kernels order them.
  const std::vector<Run> whole{run(0, tokens)};
  std::vector<Run> windows;
  for (uint32_t top = 0, first = 0; top < grid.height; top += kWindowSide)
    for (uint32_t left = 0; left < grid.width; left += kWindowSide) {
      const uint32_t rows = std::min(kWindowSide, grid.height - top) * std::min(kWindowSide, grid.width - left);
      windows.push_back(run(first, rows));
      first += rows;
    }

  const auto addBegin = [&] {
  graph.add("muse_glimmer_vision_patchify", {pixels, scratch(Scratch::Patches)}, frameParams, {tokens, 1, 1});
  // The patch embedding adds to the positions, and the LayerNorm after it starts the residual stream.
  graph.add("muse_glimmer_vision_prepare_positions",
            {model_.positionTable, hidden, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)}, gridParams,
            {tokens, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches), hidden,
             tokens, DenseEpilogue::Residual);
  Normalization::addLayer(graph, hidden, model_.inputNorm, hidden, hiddenSize, tokens, epsilon, FloatOutput::Float32);
  };

  const auto addBlock = [&](uint32_t index) {
    const VisionBlock &block = model_.blocks[index];
    Normalization::addLayer(graph, hidden, block.norm1, normalized, hiddenSize, tokens, epsilon);
    dense_.add(graph, block.qkv, 2 * hiddenSize, hiddenSize, normalized, queryKey, tokens);
    dense_.add(graph, block.values, hiddenSize, hiddenSize, normalized, values, tokens);
    graph.add("muse_glimmer_vision_rope", {queryKey, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)},
              {tokens, 1, 1});
    for (const Run &attention : museGlimmerAttendsWhole(index, layout.depth) ? whole : windows)
      attention_.add(graph, attention.tensors, heads, head, attention.rows, scale);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, tokens, DenseEpilogue::Residual);
    Normalization::addLayer(graph, hidden, block.norm2, normalized, hiddenSize, tokens, epsilon);
    for (uint32_t first = 0; first < tokens; first += kMlpRows) {
      const uint32_t rows = std::min(kMlpRows, tokens - first);
      dense_.add(graph, block.upProjection, layout.intermediateSize, hiddenSize,
                 from(normalized, first, hiddenSize, kBf16Bytes), intermediate, rows, DenseEpilogue::GeluErf);
      dense_.add(graph, block.downProjection, hiddenSize, layout.intermediateSize, intermediate,
                 from(hidden, first, hiddenSize, kFloatBytes), rows, DenseEpilogue::Residual);
    }
  };

  if (!opened_.load) {
    addBegin();
    for (uint32_t index = 0; index < layout.depth; ++index) addBlock(index);
  } else {
    // Opened stream state; `load` is empty for an in-memory tower.
    static_assert(VisionStream::kSlots == 2);
    const auto &load = opened_.load;
    graph.host([load] { load(0); load(1); }, {}, metal::HostStepGpu::Idle, {}, addBegin,
               {opened_.slots.begin(), opened_.slots.end()});
    addBlock(0);
    for (uint32_t index = 1; index < layout.depth; ++index) {
      if (index + 1 == layout.depth) {
        addBlock(index);
        break;
      }
      graph.host([load, next = index + 1] { load(next); }, {}, metal::HostStepGpu::Idle, {}, [&] { addBlock(index); },
                 {opened_.slots[(index + 1) % VisionStream::kSlots]});
    }
  }

  // The projector's first rows reuse the v rows' space, its second ones the merger input's.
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
