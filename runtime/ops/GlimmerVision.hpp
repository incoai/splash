#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <cstdint>

namespace splash::ops {

// Muse Glimmer's vision tower (kMuseGlimmerVisionLayout), from an image
// resized to whole 28-pixel merge units (the frontend's preparation,
// server/glimmer_images.py) to bf16 language embeddings:
//  - patchify: 14-pixel RGB patches of two equal frames in the tower's
//    window-major order, normalized by the processor's mean and deviation;
//  - their embedding (no bias) added to the learned 32x32 position table
//    resampled to the grid, then a LayerNorm (inputNorm) that starts the
//    fp32 residual stream;
//  - 50 pre-norm blocks: attention of 16 heads of 96 with a 2D RoPE, within
//    windows of 32x32 patches but on every fourth block and the last
//    (fullAttention), and an exact-GELU MLP of 8960;
//  - a LayerNorm (mergerNorm), four neighbours (2x2) to a row of 6144, an
//    adapter of two GELU projections of 4096 (projectorHiddenSize) and a projection into the text
//    width, whose fp32 rows an RMS norm of weight one rounds to bf16 in
//    raster order.
// Every matrix is bf16 or Q8_0 planes (a Q8_0 projector's, the dense
// operator's GGUF tile), activations bf16 between fp32 epilogues, the
// residual fp32. Its own kernels are shared/glimmer_vision.metal's; its
// projections are the shared dense operator.
class GlimmerVision final : public ImageEncoder {
public:
  // Whether block `index` of a tower of `depth` blocks attends the whole
  // image: every fourth and the last (vision_config layer_types).
  [[nodiscard]] static constexpr bool fullAttention(uint32_t index, uint32_t depth) noexcept {
    return (index + 1) % 4 == 0 || index + 1 == depth;
  }

  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  // Throws unless `model` holds every weight of the tower its layout names.
  GlimmerVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);
  GlimmerVision(const GlimmerVision &) = delete;
  GlimmerVision &operator=(const GlimmerVision &) = delete;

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
