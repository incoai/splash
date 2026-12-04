#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace splash::ops {

// The vision towers whose kernels Splash holds, each behind its encoder
// (ImageEncoder): Qwen3.5's (ops::Vision), a ViT over 16-pixel patches of two
// frames whose merger has a LayerNorm of its own; Inkling 2's
// (ops::InklingVision), a ViT with a class token and LayerScale over
// 20-pixel patches of one frame, merged into a projector without biases; and
// DeepSeek-V4.1's (ops::DeepSeek41Vision), a 32-layer RMSNorm+SwiGLU ViT over
// 14-pixel patches with 2D RoPE, 3x3 aligner and image boundary tokens.
enum class VisionTower : uint8_t { Qwen, Inkling, DeepSeek41 };

// A vision tower's geometry. The defaults are Qwen3.5's 27 blocks;
// outputHiddenSize, the width of the text model its merger projects into, is
// each family's, its target's hidden size (visionLayout), and a family's
// layout names its tower (QwenHybridLayout::visionTower).
// paddedPatchDimension is the patch embedding's input width as its image
// stores it, padded with zero columns to whole GEMM chunks of 128.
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

// DeepSeek-V4.1 视觉编码器布局（deepseek_v41_vision）：32 层 ViT（1024 维、16 头×64、SwiGLU 2816），
// 14x14 单帧 RGB 补丁（588 维，零填充至 640 维对齐 128 列瓦片），2D RoPE，3x3 空间展开（9216 维）与 2 层 Aligner。
inline constexpr VisionLayout kDeepSeek41VisionLayout{.tower = VisionTower::DeepSeek41,
                                                      .depth = 32,
                                                      .hiddenSize = 1024,
                                                      .patchDimension = 588,
                                                      .paddedPatchDimension = 640,
                                                      .intermediateSize = 2816,
                                                      .paddedIntermediateSize = 2816,
                                                      .mergedHiddenSize = 9216,
                                                      .heads = 16,
                                                      .headDimension = 64,
                                                      .positionGridSide = 0,
                                                      .patchSize = 14,
                                                      .spatialMerge = 3};

// DeepSeek-V4.1 视觉补丁边长与单图语言模型 token 上限。
inline constexpr uint32_t kDeepSeek41ImagePatchPixels = 14;
inline constexpr uint32_t kDeepSeek41VisionDownsample = 3;
inline constexpr uint32_t kDeepSeek41MaxImageTokens = 1024;

// The layout of `tower` whose merger projects into a text model of
// `outputHiddenSize`.
[[nodiscard]] constexpr VisionLayout visionLayout(VisionTower tower, uint32_t outputHiddenSize) noexcept {
  VisionLayout layout = tower == VisionTower::Inkling      ? kInklingVisionLayout
                        : tower == VisionTower::DeepSeek41 ? kDeepSeek41VisionLayout
                                                           : VisionLayout{};
  layout.outputHiddenSize = outputHiddenSize;
  return layout;
}

// A block's weights, bf16, or an Inkling projector's projections Q8_0
// (DenseWeights::quantized). Inkling's tower scales its attention's
// and MLP's outputs per channel before each residual add (LayerScale, its
// output projections' DenseWeights::scale); Qwen's has no scales.
struct VisionBlock final {
  LayerNormWeights norm1;
  DenseWeights qkv;
  DenseWeights projection;
  LayerNormWeights norm2;
  DenseWeights upProjection;
  DenseWeights downProjection;
};

// A tower's weights, bf16 but for an Inkling projector's Q8_0 projections.
// Qwen's merger norms the blocks' output
// (mergerNorm). Inkling's prepends a class token, its embedding and its
// position as two rows (classToken), and norms the embeddings before the
// blocks (inputNorm); its merger projections have zero biases, as its patch
// embedding has, and its image stores them so.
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
  // DeepSeek-V4.1 视觉边界特殊嵌入（BF16 [3][outputHiddenSize]：依次为 image_start、image_newline、image_end）。
  metal::MetalBuffer imageDelimiters{};
};

// Input geometry shared by the frontend and runtime: RGB pixels in square
// patches of the tower's side (Qwen's 16, the protocol's default, or
// Inkling's 20), and the maximum number of patches per image.
inline constexpr uint32_t kImagePatchPixels = 16;
inline constexpr uint32_t kImageChannels = 3;
inline constexpr uint32_t kMaximumImagePatches = 16384;
[[nodiscard]] constexpr uint64_t imagePixelBytes(uint32_t gridHeight, uint32_t gridWidth,
                                                 uint32_t patchPixels) noexcept {
  return uint64_t{gridHeight} * patchPixels * gridWidth * patchPixels * kImageChannels;
}
// Patch-grid sides are multiples of the 2x2 spatial merge. Each merged token
// covers four patches and follows row-major order over the merged grid.
struct ImageGrid final {
  uint32_t height = 0; // patches
  uint32_t width = 0;
  // The image's own pixels at its top left, before the padding to whole
  // tokens (zero: the whole grid), which an Inkling tower's encoder takes as
  // its reference pads them.
  uint32_t contentHeight = 0;
  uint32_t contentWidth = 0;

  [[nodiscard]] bool valid() const noexcept {
    return height >= 2 && width >= 2 && height % 2 == 0 && width % 2 == 0;
  }
  // 功能：按视觉塔补丁边长校验图像补丁网格是否合法（DeepSeek-V4.1 的 14px 允许任意正整数网格且合并后 token 不超上限）。
  // 参数：patchPixels 补丁边长像素数（14 为 DeepSeek-V4.1，16 为 Qwen，20 为 Inkling）。
  // 返回值：合法返回 true，否则返回 false。
  [[nodiscard]] bool validFor(uint32_t patchPixels) const noexcept {
    if (patchPixels == kDeepSeek41ImagePatchPixels) {
      return height >= 1 && width >= 1 && patches() <= kMaximumImagePatches &&
             tokensFor(patchPixels) <= kDeepSeek41MaxImageTokens;
    }
    return valid() && patches() <= kMaximumImagePatches;
  }
  // Exact for any sides, so a grid past a patch limit cannot wrap under it.
  [[nodiscard]] uint64_t patches() const noexcept {
    return uint64_t{height} * width;
  }
  [[nodiscard]] uint32_t mergedTokens() const noexcept {
    return (height / 2) * (width / 2);
  }
  // 功能：计算指定补丁边长下该图像网格在语言模型中占用的总 token 数（含 DeepSeek-V4.1 的首尾及行尾边界符）。
  // 参数：patchPixels 补丁边长像素数。
  // 返回值：语言模型占位 token 总数。
  [[nodiscard]] uint32_t tokensFor(uint32_t patchPixels) const noexcept {
    if (patchPixels == kDeepSeek41ImagePatchPixels) {
      const uint32_t llmH = (height + kDeepSeek41VisionDownsample - 1u) / kDeepSeek41VisionDownsample;
      const uint32_t llmW = (width + kDeepSeek41VisionDownsample - 1u) / kDeepSeek41VisionDownsample;
      return llmH * (llmW + 1u) + 2u;
    }
    return mergedTokens();
  }
  // The bytes of its pixels in patches of `patchPixels` a side.
  [[nodiscard]] uint64_t pixelBytes(uint32_t patchPixels) const noexcept {
    return imagePixelBytes(height, width, patchPixels);
  }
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
    return scratch_[static_cast<uint32_t>(tensor)];
  }
  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  DenseLinear dense_;
  metal::MetalBuffer arena_;
  metal::MetalBuffer scratch_[static_cast<uint32_t>(Scratch::Count)];
};

} // namespace splash::ops
