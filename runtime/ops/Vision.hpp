#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace splash::ops {

// The vision towers whose kernels Splash holds, each behind its encoder
// (ImageEncoder): Qwen3.5's (ops::Vision), a ViT over 16-pixel patches of two
// frames whose merger has a LayerNorm of its own; Inkling 2's
// (ops::InklingVision), a ViT with a class token and LayerScale over
// 20-pixel patches of one frame, merged into a projector without biases;
// Muse Glimmer 1.5's (ops::MuseGlimmerVision), a ViT attending in windows
// over 14-pixel patches of two frames, merged into a projector of three
// matrices without biases; and Gemma 4's (ops::Gemma4Vision), a ViT of
// sandwich blocks with a 2D RoPE whose 3x3 windows of 16-pixel patches are
// pooled into one soft token each.
enum class VisionTower : uint8_t { Qwen, Inkling, MuseGlimmer, Gemma4 };

// A vision tower's geometry. The defaults are Qwen3.5's 27 blocks;
// outputHiddenSize, the width of the text model its merger projects into, is
// each family's, its target's hidden size (visionLayout), and a family's
// layout names its tower (QwenHybridLayout::visionTower).
// paddedPatchDimension is the patch embedding's input width as its image
// stores it, padded with zero columns to whole GEMM chunks of 128.
// projectorHiddenSize is the width between a projector's matrices where it
// has three (Muse Glimmer's), 0 for a merger of two. videoPool is the side of
// the average pool a tower that takes a video applies to each of its
// temporal groups' patch grids after its last LayerNorm, before the merge
// (Muse Glimmer's 2: video_compression_ratio 4), 0 for a tower of images
// alone.
struct VisionLayout final {
  VisionTower tower = VisionTower::Qwen;
  uint32_t depth = 27;
  uint32_t hiddenSize = 1152;
  uint32_t patchDimension = 1536;
  uint32_t paddedPatchDimension = 1536;
  uint32_t intermediateSize = 4304;
  uint32_t paddedIntermediateSize = 4352;
  uint32_t mergedHiddenSize = 4608;
  uint32_t outputHiddenSize = 0;
  uint32_t heads = 16;
  uint32_t headDimension = 72;
  uint32_t positionGridSide = 48;
  uint32_t patchSize = 16;
  uint32_t spatialMerge = 2;
  uint32_t projectorHiddenSize = 0;
  uint32_t videoPool = 0;

  bool operator==(const VisionLayout &) const = default;
};

// Inkling 2's tower (clip.vision.projector_type inkling2v): 23 blocks of
// width 1024, 16 heads of 64, an MLP of 4096, 20-pixel RGB patches (1200
// values, stored padded to 1280), a learned 32x32 position grid, and a 2x2
// merge into a projector whose hidden width is the merged one, 4096.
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

// Gemma 4's tower (google/gemma-4-26B-A4B-it's vision_config): 27 blocks of
// 1152 over 16-pixel patches whose 768 values the patch embedding reads as
// they are, a learned position table per axis of 10240 rows
// (positionGridSide), and pooling of 3x3 windows (spatialMerge) that
// averages, so the projector reads the tower's width (mergedHiddenSize).
inline constexpr VisionLayout kGemma4VisionLayout{.tower = VisionTower::Gemma4,
                                                  .depth = 27,
                                                  .hiddenSize = 1152,
                                                  .patchDimension = 768,
                                                  .paddedPatchDimension = 768,
                                                  .intermediateSize = 4304,
                                                  .paddedIntermediateSize = 4352,
                                                  .mergedHiddenSize = 1152,
                                                  .heads = 16,
                                                  .headDimension = 72,
                                                  .positionGridSide = 10240,
                                                  .patchSize = 16,
                                                  .spatialMerge = 3};

// Muse Glimmer 1.5's tower (clip.vision.projector_type muse-glimmer-1.5): 50
// blocks of width 1536, 16 heads of 96, an MLP of 8960, 14-pixel RGB patches
// of two frames (1176 values, stored padded to 1280), a learned 32x32
// position grid, and a 2x2 merge into a projector of three matrices, from
// the merged width, 6144, through two of 4096.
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

// Whether block `block` of a Muse Glimmer tower of `depth` blocks attends the
// whole image instead of each window: every fourth and the last (its
// configuration's layer_types, full_attention).
[[nodiscard]] constexpr bool museGlimmerAttendsWhole(uint32_t block, uint32_t depth) noexcept {
  return (block + 1) % 4 == 0 || block == depth - 1;
}

// A tower's row in the table of towers: its layout into a text model of no
// width, and whether its weights set its depth and its projector's width,
// which its kernels then take at any value (Muse Glimmer's: a test's smaller
// tower, muse_glimmer_image_rows_test.mm). The kernels fix every other
// dimension (kernelsTake).
struct VisionTowerRow final {
  VisionLayout layout;
  bool weightsSetDepthAndProjector = false;
};

// The row of `tower`.
[[nodiscard]] constexpr VisionTowerRow visionTowerRow(VisionTower tower) noexcept {
  if (tower == VisionTower::Inkling) return {.layout = kInklingVisionLayout};
  if (tower == VisionTower::MuseGlimmer)
    return {.layout = kMuseGlimmerVisionLayout, .weightsSetDepthAndProjector = true};
  if (tower == VisionTower::Gemma4) return {.layout = kGemma4VisionLayout};
  return {.layout = VisionLayout{}};
}

// The layout of `tower` whose merger projects into a text model of
// `outputHiddenSize`.
[[nodiscard]] constexpr VisionLayout visionLayout(VisionTower tower, uint32_t outputHiddenSize) noexcept {
  VisionLayout layout = visionTowerRow(tower).layout;
  layout.outputHiddenSize = outputHiddenSize;
  return layout;
}

// Whether the kernels of the tower `layout` names encode a tower of it, into
// a text model of any width: they fix its widths, heads, patches and grid
// (visionLayout), and its depth and projector width but where its weights set
// them (VisionTowerRow). Each encoder refuses another (ImageEncoder::make),
// and the warm-up prepares none for it (ImageEncoder::preparePipelines).
[[nodiscard]] constexpr bool kernelsTake(const VisionLayout &layout) noexcept {
  VisionLayout kernels = visionLayout(layout.tower, layout.outputHiddenSize);
  if (visionTowerRow(layout.tower).weightsSetDepthAndProjector && layout.depth && layout.projectorHiddenSize) {
    kernels.depth = layout.depth;
    kernels.projectorHiddenSize = layout.projectorHiddenSize;
  }
  return layout.outputHiddenSize && layout == kernels;
}

// A block's weights, bf16, or an Inkling projector's projections Q8_0
// (DenseWeights::quantized). Inkling's tower scales its attention's
// and MLP's outputs per channel before each residual add (LayerScale, its
// output projections' DenseWeights::scale); Qwen's has no scales. Muse
// Glimmer's holds q and k in qkv and v apart (values), its mmproj storing
// them in two formats (Q4_1, Q8_0), as the MLP's up and down projections.
// Gemma 4's blocks are RMS-normed (norm1 and norm2's weight alone) with norms
// of their own: per head on q and k, after the attention and after the MLP,
// whose gate is gateProjection.
struct VisionBlock final {
  LayerNormWeights norm1;
  DenseWeights qkv;
  DenseWeights projection;
  LayerNormWeights norm2;
  DenseWeights upProjection;
  DenseWeights downProjection;
  DenseWeights values{};
  metal::MetalBuffer queryNorm{};
  metal::MetalBuffer keyNorm{};
  metal::MetalBuffer postAttentionNorm{};
  DenseWeights gateProjection{};
  metal::MetalBuffer postFeedForwardNorm{};
};

// A tower's weights, bf16 but for an Inkling projector's Q8_0 projections
// and a Muse Glimmer projector's Q4_1 and Q8_0 ones.
// Qwen's merger norms the blocks' output
// (mergerNorm). Inkling's prepends a class token, its embedding and its
// position as two rows (classToken), and norms the embeddings before the
// blocks (inputNorm); its merger projections have zero biases, as its patch
// embedding has, and its image stores them so. Muse Glimmer's norms the
// embeddings before the blocks and their output after them (inputNorm,
// mergerNorm), and its projector has a matrix between the merger's two
// (mergerHiddenProjection), all three with zero biases. Gemma 4's holds a
// position table per axis (positionTable, the two stacked), standardizes its
// pooled rows (standardBias, standardScale) and projects them with
// mergerDownProjection alone.
struct VisionWeights final {
  VisionLayout layout;
  DenseWeights patchEmbedding;
  metal::MetalBuffer positionTable;
  std::vector<VisionBlock> blocks;
  LayerNormWeights mergerNorm;
  DenseWeights mergerUpProjection;
  DenseWeights mergerDownProjection;
  metal::MetalBuffer classToken{};
  LayerNormWeights inputNorm{};
  DenseWeights mergerHiddenProjection{};
  metal::MetalBuffer standardBias{};
  metal::MetalBuffer standardScale{};
};

// Input geometry shared by the frontend and runtime: RGB pixels in square
// patches of the tower's side (Qwen's 16, the protocol's default, Inkling's
// 20 or Muse Glimmer's 14), and the maximum number of patches per image.
inline constexpr uint32_t kImagePatchPixels = 16;
inline constexpr uint32_t kImageChannels = 3;
inline constexpr uint32_t kMaximumImagePatches = 16384;
// The frames of a video's temporal group, which a tower that takes video
// embeds into each patch (its configuration's patch_temporal): Muse Glimmer's
// patch width holds them, from which the loader takes a patch's frames
// (model::requireVisionLayout).
inline constexpr uint32_t kVideoGroupFrames = 2;
static_assert(kMuseGlimmerVisionLayout.patchDimension == kImageChannels * kVideoGroupFrames *
                                                             kMuseGlimmerVisionLayout.patchSize *
                                                             kMuseGlimmerVisionLayout.patchSize,
              "a Muse Glimmer patch holds a video group's frames");
[[nodiscard]] constexpr uint64_t imagePixelBytes(uint32_t gridHeight, uint32_t gridWidth,
                                                 uint32_t patchPixels) noexcept {
  return uint64_t{gridHeight} * patchPixels * gridWidth * patchPixels * kImageChannels;
}
// Patch-grid sides are multiples of the 2x2 spatial merge. Each merged token
// covers four patches and follows row-major order over the merged grid.
// A grid of two frames is a video's temporal group, whose tower embeds each
// patch across both and pools its patch grid `pool` x `pool` before the
// merge (VisionLayout::videoPool): its sides are multiples of 2 * pool, and
// each of its tokens covers 4 * pool * pool patches.
struct ImageGrid final {
  uint32_t height = 0; // patches
  uint32_t width = 0;
  // The image's own pixels at its top left, before the padding to whole
  // tokens (zero: the whole grid), which an Inkling tower's encoder takes as
  // its reference pads them.
  uint32_t contentHeight = 0;
  uint32_t contentWidth = 0;
  // The frames its pixels hold, back to back (an image's one), and the pool
  // of a video's group (1 for an image).
  uint32_t frames = 1;
  uint32_t pool = 1;

  // One frame or a temporal group (kVideoGroupFrames), an image never pooled;
  // its tower checks the pool it gives a group (VisionLayout::videoPool). A
  // pool of no side, or one so wide that merge * pool wraps, is no grid's:
  // the bound keeps the unit below from wrapping to 0 for a tower's merge
  // (spatialMerge, `merge`), whose units its sides hold whole.
  [[nodiscard]] bool valid(uint32_t merge = 2) const noexcept {
    if (!merge || !frames || frames > kVideoGroupFrames || !pool || pool > kMaximumImagePatches ||
        (frames == 1 && pool != 1))
      return false;
    const uint32_t unit = merge * pool;
    return height >= unit && width >= unit && height % unit == 0 && width % unit == 0;
  }
  // Exact for any sides, so a grid past a patch limit cannot wrap under it.
  [[nodiscard]] uint64_t patches() const noexcept {
    return uint64_t{height} * width;
  }
  [[nodiscard]] uint32_t mergedTokens(uint32_t merge = 2) const noexcept {
    return (height / (merge * pool)) * (width / (merge * pool));
  }
  // The bytes of its pixels in patches of `patchPixels` a side, every
  // frame's.
  [[nodiscard]] uint64_t pixelBytes(uint32_t patchPixels) const noexcept {
    return imagePixelBytes(height, width, patchPixels) * frames;
  }
};

// Throws unless an encoder's patch count, which sizes its scratch, is a
// positive multiple of four.
void requireEncoderPatches(uint32_t maximumPatches);

// An encoder's scratch tensors in one arena Metal allocates once, each of
// whole pages after the one before, as large as the encoder reports
// (ImageEncoder::arenaBytes). New backend buffers are zero-filled, so the
// padding rows whole tiles read start finite.
class ScratchArena final {
public:
  // Its bytes for tensors of `sizes`; throws when they overflow.
  [[nodiscard]] static uint64_t bytes(std::span<const uint64_t> sizes);

  ScratchArena() = default;
  ScratchArena(metal::MetalBackend &backend, std::span<const uint64_t> sizes);

  // Tensor `tensor` of the sizes it was made of.
  [[nodiscard]] const metal::MetalBuffer &operator[](uint32_t tensor) const noexcept { return views_[tensor]; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return arena_.allocatedBytes(); }

private:
  metal::MetalBuffer arena_;
  std::vector<metal::MetalBuffer> views_;
};

// A GPU vision encoder with one reusable scratch arena sized for
// maximumPatches. encode() appends one image's dispatches, from its uint8 RGB
// pixels in the tower's patches to bf16 language embeddings in the caller's
// buffer, a row of layout.outputHiddenSize per merged token, so the arena can
// be released after encoding while later chunks copy the image's rows into
// their hidden rows (ops::RowCopy). The runtime holds whichever tower its
// model has behind this interface.
class ImageEncoder {
public:
  virtual ~ImageEncoder() = default;

  // The scratch footprint of the layout's tower's encoder before
  // construction, so the caller can reserve it.
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);
  // The encoder of the tower the weights' layout names; throws unless they
  // hold every weight of it.
  [[nodiscard]] static std::shared_ptr<ImageEncoder> make(metal::MetalBackend &backend, const VisionWeights &model,
                                                          uint32_t maximumPatches);
  // Creates the pipelines an image of any size encodes with, encoding none,
  // on an encoder of the fewest patches (MetalBackend::preparePipelines);
  // none for a tower its kernels do not take (kernelsTake).
  static void preparePipelines(metal::MetalBackend &backend, const VisionWeights &model);

  // Its scratch arena as Metal allocates it (MetalBuffer::allocatedBytes).
  [[nodiscard]] virtual uint64_t arenaBytes() const noexcept = 0;
  // The most patches an image it encodes may have.
  [[nodiscard]] virtual uint32_t maximumPatches() const noexcept = 0;
  virtual void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
                      const metal::MetalBuffer &embeddings) const = 0;
};

// Qwen3.5's tower, from resized pixels. Its projections, LayerNorms and
// attention are the shared dense operators (ops/DenseLinear.hpp,
// ops/Normalization.hpp, ops/DenseAttention.hpp).
class Vision final : public ImageEncoder {
public:
  // Scratch footprint before construction, so the caller can reserve it.
  [[nodiscard]] static uint64_t
  scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  // Throws unless `model` holds every weight of the tower its layout names.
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
              const metal::MetalBuffer &embeddings) const override;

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
  ScratchArena arena_;
};

} // namespace splash::ops
