#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <vector>

namespace splash::ops {

// Muse Glimmer 1.5's vision tower (kGlimmerVisionLayout), from an image's
// pixels resized to whole 28-pixel merge units (the frontend's preparation,
// server/images.py) to bf16 language embeddings:
//  - patchify: 14-pixel RGB patches normalized (x / 255 - 0.5) / 0.5, one row
//    each, window-major (glimmer_vision.metal gives the order);
//  - their embedding (no bias; the mmproj's two frame kernels summed) plus
//    the learned 32x32 position table resampled to the grid (bilinear,
//    half-pixel, zero padding, rows over rows: ij indexing);
//  - a LayerNorm (ln_pre, epsilon 1e-5) that starts the fp32 residual stream;
//  - 50 pre-norm blocks: attention of 16 heads of 96 with an axial 2D RoPE
//    (NeoX halves, columns then rows, theta 10000), within each window of
//    32x32 patches but on blocks 3, 7, ..., 47 and 49, which attend the whole
//    image; and an exact-GELU MLP of 8960;
//  - ln_post, four neighbours (2x2) to a row of 6144, into the projector:
//    6144 -> GELU -> 4096 -> GELU -> 4096 -> the text width, then a
//    weightless RMSNorm, each merged token written to its raster row.
// Every matrix is bf16 (the mmproj's Q4_1 and Q8_0 ones dequantized at load),
// the residual fp32, and the activations between its updates IEEE half, not
// the shallower towers' bf16. Rounded to bf16 at every norm, projection,
// rotation, attention and GELU, the embeddings of the parity fixture lay 3.5%
// relative from an fp32 tower's (worst row 0.21): the last 25 blocks carry a
// rounding 0.4% at block 25 to 3.6% (a numpy tower rounding at the engine's
// places), each place alone 1.1-2.4%. Half holds the same bytes with three
// more bits of mantissa, at the same tower time: 1.2% (worst row 0.09), what
// the bf16 weights alone leave. The largest activation on the fixture, a GELU
// output, is 7.6e3 against half's 65504, past which a projection stores the
// largest finite half.
class GlimmerVision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);
  // Whether block `index` attends the whole image rather than its windows
  // (vision_config.layer_types full_attention).
  [[nodiscard]] static constexpr bool fullAttention(uint32_t index) noexcept {
    return index % 4 == 3 || index == 49;
  }
  // The window-major token ranges of a grid's windows, (first, count) each.
  struct Window final {
    uint32_t first = 0;
    uint32_t count = 0;
  };
  [[nodiscard]] static std::vector<Window> windows(ImageGrid grid);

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
  metal::MetalBackend &backend_;
  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  DenseLinear dense_;
  metal::MetalBuffer arena_;
  metal::MetalBuffer scratch_[static_cast<uint32_t>(Scratch::Count)];
};

} // namespace splash::ops
