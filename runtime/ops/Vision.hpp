#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/DenseAttention.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace splash::ops {

inline constexpr uint64_t kBf16Bytes = 2, kFloatBytes = 4;

enum class VisionTower : uint8_t { Qwen, Inkling, MuseGlimmer, Pixtral, Hy4 };

// A vision tower's geometry; the defaults are Qwen3.5's.
struct VisionLayout final {
  VisionTower tower = VisionTower::Qwen;
  uint32_t depth = 27;
  uint32_t hiddenSize = 1152;
  uint32_t patchDimension = 1536;
  // With zero columns up to whole GEMM chunks.
  uint32_t paddedPatchDimension = 1536;
  uint32_t intermediateSize = 4304;
  uint32_t paddedIntermediateSize = 4352;
  uint32_t mergedHiddenSize = 4608;
  // The text model's hidden size.
  uint32_t outputHiddenSize = 0;
  uint32_t heads = 16;
  uint32_t headDimension = 72;
  // Of a learned table; 0 for a tower without one.
  uint32_t positionGridSide = 48;
  uint32_t patchSize = 16;
  uint32_t spatialMerge = 2;
  // The width between the matrices of a projector of three; 0 for two.
  uint32_t projectorHiddenSize = 0;
  // The side of the average pool over a video's patch grids; 0 for a tower of images alone.
  uint32_t videoPool = 0;
  // Whether a token of the text model's stands between two rows of an image's.
  bool rowBreaks = false;
  // Whether the tower ends each row of an image's merged tokens with a row of its own.
  bool rowNewlines = false;

  bool operator==(const VisionLayout &) const = default;
};

// The tower of clip.vision.projector_type inkling2v.
inline constexpr VisionLayout kInklingVisionLayout{.tower = VisionTower::Inkling,
                                                   .depth = 23,
                                                   .hiddenSize = 1024,
                                                   .patchDimension = 1200,
                                                   .paddedPatchDimension = 1280,
                                                   .intermediateSize = 4096,
                                                   .paddedIntermediateSize = 4096,
                                                   .mergedHiddenSize = 4096,
                                                   .heads = 16,
                                                   .headDimension = 64,
                                                   .positionGridSide = 32,
                                                   .patchSize = 20,
                                                   .spatialMerge = 2};

// The tower of clip.vision.projector_type hy_v4_flash: Qwen3.5's blocks without RoPE, over patches of one frame.
inline constexpr VisionLayout kHy4VisionLayout{.tower = VisionTower::Hy4,
                                               .patchDimension = 768,
                                               .paddedPatchDimension = 768,
                                               .outputHiddenSize = 3072,
                                               .positionGridSide = 128,
                                               .rowNewlines = true};

// The tower of clip.vision.projector_type muse-glimmer-1.5.
inline constexpr VisionLayout kMuseGlimmerVisionLayout{.tower = VisionTower::MuseGlimmer,
                                                       .depth = 50,
                                                       .hiddenSize = 1536,
                                                       .patchDimension = 1176,
                                                       .paddedPatchDimension = 1280,
                                                       .intermediateSize = 8960,
                                                       .paddedIntermediateSize = 8960,
                                                       .mergedHiddenSize = 6144,
                                                       .heads = 16,
                                                       .headDimension = 96,
                                                       .positionGridSide = 32,
                                                       .patchSize = 14,
                                                       .spatialMerge = 2,
                                                       .projectorHiddenSize = 4096,
                                                       .videoPool = 2};

// The tower of clip.projector_type pixtral with a patch merger. Its first projector matrix merges four patches.
inline constexpr VisionLayout kPixtralVisionLayout{.tower = VisionTower::Pixtral,
                                                   .depth = 30,
                                                   .hiddenSize = 2048,
                                                   .patchDimension = 588,
                                                   .paddedPatchDimension = 640,
                                                   .intermediateSize = 6144,
                                                   .paddedIntermediateSize = 6144,
                                                   .mergedHiddenSize = 8192,
                                                   .heads = 16,
                                                   .headDimension = 128,
                                                   .positionGridSide = 0,
                                                   .patchSize = 14,
                                                   .spatialMerge = 2,
                                                   .projectorHiddenSize = 2048,
                                                   .rowBreaks = true};

// Whether a Muse Glimmer block attends the whole image instead of each window.
[[nodiscard]] constexpr bool museGlimmerAttendsWhole(uint32_t block, uint32_t depth) noexcept {
  return (block + 1) % 4 == 0 || block == depth - 1;
}

[[nodiscard]] constexpr VisionLayout visionLayout(VisionTower tower, uint32_t outputHiddenSize) noexcept {
  VisionLayout layout = tower == VisionTower::Inkling       ? kInklingVisionLayout
                        : tower == VisionTower::MuseGlimmer ? kMuseGlimmerVisionLayout
                        : tower == VisionTower::Pixtral     ? kPixtralVisionLayout
                        : tower == VisionTower::Hy4         ? kHy4VisionLayout
                                                            : VisionLayout{};
  layout.outputHiddenSize = outputHiddenSize;
  return layout;
}

// Whether the tower's kernels encode this layout, for a text model of any width; Muse Glimmer's take any depth and
// projector width.
[[nodiscard]] constexpr bool kernelsTake(const VisionLayout &layout) noexcept {
  VisionLayout kernels = visionLayout(layout.tower, layout.outputHiddenSize);
  if (layout.tower == VisionTower::MuseGlimmer && layout.depth && layout.projectorHiddenSize) {
    kernels.depth = layout.depth;
    kernels.projectorHiddenSize = layout.projectorHiddenSize;
  }
  return layout.outputHiddenSize && layout == kernels;
}

// bf16, or projections as their source quantizes them. The members with initializers belong to some towers alone:
// `values` where q and k are stored apart from v, `gateProjection` for a gated MLP. An RMS norm has no bias.
struct VisionBlock final {
  LayerNormWeights norm1;
  DenseWeights qkv;
  DenseWeights projection;
  LayerNormWeights norm2;
  DenseWeights upProjection;
  DenseWeights downProjection;
  DenseWeights values{};
  DenseWeights gateProjection{};
};

// bf16, or projections as their source quantizes them. The members with initializers belong to some towers alone.
struct VisionWeights final {
  VisionLayout layout;
  DenseWeights patchEmbedding;
  metal::MetalBuffer positionTable;
  std::vector<VisionBlock> blocks;
  // Hy4's merger norm is an RMSNorm, whose bias the image holds as zeros.
  LayerNormWeights mergerNorm;
  DenseWeights mergerUpProjection;
  DenseWeights mergerDownProjection;
  // Two rows: the class token's embedding and its position.
  metal::MetalBuffer classToken{};
  // Norms the embeddings before the blocks.
  LayerNormWeights inputNorm{};
  // Hy4's, after each row of merged tokens.
  metal::MetalBuffer newline{};
  DenseWeights mergerHiddenProjection{};
};

// The protocol's defaults for RGB pixels in square patches, and the most patches of an image.
inline constexpr uint32_t kImagePatchPixels = 16;
inline constexpr uint32_t kImageChannels = 3;
inline constexpr uint32_t kMaximumImagePatches = 16384;
// The frames that a tower which takes video embeds into each patch.
inline constexpr uint32_t kVideoGroupFrames = 2;
static_assert(kMuseGlimmerVisionLayout.patchDimension == kImageChannels * kVideoGroupFrames *
                                                             kMuseGlimmerVisionLayout.patchSize *
                                                             kMuseGlimmerVisionLayout.patchSize,
              "a Muse Glimmer patch holds a video group's frames");
[[nodiscard]] constexpr uint64_t imagePixelBytes(uint32_t gridHeight, uint32_t gridWidth,
                                                 uint32_t patchPixels) noexcept {
  return uint64_t{gridHeight} * patchPixels * gridWidth * patchPixels * kImageChannels;
}
// Sides are in patches and multiples of 2 * pool; a merged token covers 4 * pool * pool patches, row-major. Two frames
// are a video's temporal group.
struct ImageGrid final {
  uint32_t height = 0;
  uint32_t width = 0;
  // The image's own pixels at its top left, before the padding to whole tokens; zero means the whole grid.
  uint32_t contentHeight = 0;
  uint32_t contentWidth = 0;
  // Frames lie back to back; an image has one frame and a pool of 1.
  uint32_t frames = 1;
  uint32_t pool = 1;

  // The bound on the pool keeps 2 * pool from wrapping to 0.
  [[nodiscard]] bool valid() const noexcept {
    if (!frames || frames > kVideoGroupFrames || !pool || pool > kMaximumImagePatches || (frames == 1 && pool != 1))
      return false;
    const uint32_t unit = 2 * pool;
    return height >= unit && width >= unit && height % unit == 0 && width % unit == 0;
  }
  // 64 bits, so that a grid past a patch limit cannot wrap under it.
  [[nodiscard]] uint64_t patches() const noexcept {
    return uint64_t{height} * width;
  }
  [[nodiscard]] uint32_t mergedWidth() const noexcept { return width / (2 * pool); }
  [[nodiscard]] uint32_t mergedTokens() const noexcept {
    return (height / (2 * pool)) * mergedWidth();
  }
  // The tokens of the prompt it fills: with `rowBreaks` one more stands between two rows of merged tokens, with
  // `rowNewlines` one after each row.
  [[nodiscard]] uint32_t promptTokens(bool rowBreaks, bool rowNewlines = false) const noexcept {
    const uint32_t lines = height / (2 * pool);
    return mergedTokens() + (rowBreaks ? lines - 1 : rowNewlines ? lines : 0);
  }
  // Over all frames, in patches of `patchPixels` a side.
  [[nodiscard]] uint64_t pixelBytes(uint32_t patchPixels) const noexcept {
    return imagePixelBytes(height, width, patchPixels) * frames;
  }
};

// Throws unless the count is a positive multiple of four.
void requireEncoderPatches(uint32_t maximumPatches);

// An encoder's scratch tensors in one allocation, each on whole pages. New buffers are zero-filled, so the padding
// rows that whole tiles read start finite.
class ScratchArena final {
public:
  // Throws on overflow.
  [[nodiscard]] static uint64_t bytes(std::span<const uint64_t> sizes);

  ScratchArena() = default;
  ScratchArena(metal::MetalBackend &backend, std::span<const uint64_t> sizes);

  [[nodiscard]] const metal::MetalBuffer &operator[](uint32_t tensor) const noexcept { return views_[tensor]; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return arena_.allocatedBytes(); }

private:
  metal::MetalBuffer arena_;
  std::vector<metal::MetalBuffer> views_;
};

// A run of a tower's blocks. The first run embeds the patches before its blocks, the last projects the rows after them.
struct EncoderBlocks final {
  uint32_t first = 0;
  uint32_t end = 0;
};

// encode() appends one image's dispatches, from uint8 RGB pixels to a bf16 row of layout.outputHiddenSize per merged
// token (embeddingRows), on one scratch arena for up to maximumPatches. An image may take several commands, each a run
// of blocks, while no other image is encoded: the arena holds its rows between them.
class ImageEncoder {
public:
  virtual ~ImageEncoder() = default;

  // The rows encode() writes.
  [[nodiscard]] static uint32_t embeddingRows(const VisionLayout &layout, ImageGrid grid) noexcept {
    return grid.promptTokens(false, layout.rowNewlines);
  }
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);
  // Throws unless the weights are complete for the tower their layout names.
  [[nodiscard]] static std::shared_ptr<ImageEncoder> make(metal::MetalBackend &backend, const VisionWeights &model,
                                                          uint32_t maximumPatches);
  // Creates the pipelines for an image of any size without encoding one; none for a layout the kernels do not take.
  static void preparePipelines(metal::MetalBackend &backend, const VisionWeights &model);

  [[nodiscard]] virtual uint64_t arenaBytes() const noexcept = 0;
  [[nodiscard]] virtual uint32_t maximumPatches() const noexcept = 0;
  virtual void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
                      const metal::MetalBuffer &embeddings, EncoderBlocks blocks) const = 0;
};

// The products of one block's matrices and attention, which an image's time goes by.
[[nodiscard]] double blockProducts(const VisionLayout &layout, ImageGrid grid) noexcept;

class Vision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t
  scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  Vision(metal::MetalBackend &backend, const VisionWeights &model,
         uint32_t maximumPatches);
  Vision(const Vision &) = delete;
  Vision &operator=(const Vision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override {
    return arena_.allocatedBytes();
  }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override {
    return maximumPatches_;
  }

  void encode(metal::CommandGraph &graph, ImageGrid grid,
              const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings, EncoderBlocks blocks) const override;

private:
  enum class Scratch : uint32_t {
    Patches,
    RopeCos,
    RopeSin,
    Hidden,
    Normalized,
    Qkv,
    Intermediate,
    Queries,
    Keys,
    Values,
    Context,
    Count,
  };

  [[nodiscard]] const metal::MetalBuffer &scratch(Scratch tensor) const noexcept {
    return arena_[static_cast<uint32_t>(tensor)];
  }
  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  DenseLinear dense_;
  DenseAttention attention_;
  ScratchArena arena_;
};

} // namespace splash::ops
