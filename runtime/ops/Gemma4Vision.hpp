#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <cstdint>

namespace splash::ops {

// Gemma 4's vision tower (kGemma4VisionLayout, mlx-vlm's models/gemma4), from
// an image's pixels resized to whole 48-pixel pooling windows (the frontend's
// preparation, server/images.py prepare_gemma4) to bf16 language embeddings,
// one per 3x3 window of 16-pixel patches:
//  - patchify: RGB patches 2 (x / 255 - 0.5), one row each, [patch-row,
//    patch-col, channel];
//  - their embedding (no bias) plus a learned position per axis (the
//    column's row of its first table and the row's of its second);
//  - its blocks (27; any depth its weights hold): sandwich RMS norms around
//    an attention of 16 heads of 72 whose q and k are RMS-normed per head
//    with weights and v without, rotated by a 2D RoPE (a head's first 36
//    dimensions by the column, the next by the row, rotate-half within each,
//    theta 100) and unscaled, and around a GELU-tanh gated MLP of 4304;
//  - the mean of each window's nine rows times sqrt(1152), standardized,
//    RMS-normed without a weight and projected into the text width (its
//    projector, embed_vision, whose 6-bit codes preparation dequantizes into
//    BF16).
// Every matrix is bf16, activations bf16 between fp32 epilogues, the residual
// fp32. Its own kernels are shared/gemma4_vision.metal's; its projections and
// attention are the shared dense operators.
class Gemma4Vision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  // Throws unless `model` holds every weight of the tower its layout names.
  Gemma4Vision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);
  Gemma4Vision(const Gemma4Vision &) = delete;
  Gemma4Vision &operator=(const Gemma4Vision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override { return arena_.allocatedBytes(); }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override { return maximumPatches_; }

  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;

private:
  enum class Scratch : uint32_t {
    Patches,
    RopeCos,
    RopeSin,
    Hidden,
    Normalized,
    Qkv,
    Gate,
    Up,
    Queries,
    Keys,
    Values,
    Context,
    Pooled,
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
