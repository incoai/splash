#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <cstdint>

namespace splash::ops {

// Muse Glimmer 1.5's vision tower (kMuseGlimmerVisionLayout), from an image's
// pixels resized to whole 28-pixel tokens (the frontend's preparation,
// server/images.py) to bf16 language embeddings:
//  - patchify: 14-pixel RGB patches normalized x / 127.5 - 1, the frame in
//    both of a patch's temporal frames (1176 values, one row each);
//  - their embedding (no bias) plus the learned 32x32 position table
//    resampled to the grid (bilinear, half-pixel, zero past the table), and a
//    LayerNorm (epsilon 1e-5) that starts the fp32 residual stream;
//  - 50 pre-norm blocks: attention of 16 heads of 96 with an axial 2D RoPE
//    (adjacent pairs, columns then rows, theta 10000) over each window of
//    32x32 patches, but over the whole image in every fourth block and the
//    last, and an exact-GELU MLP of 8960;
//  - a LayerNorm, the 2x2 merge into rows of 6144, channel-major, and the
//    projector: 6144 -> GELU -> 4096 -> GELU -> 4096 -> the text width.
// Its output is the projector's rows: the text model's weightless RMS norm of
// its input rows, which the reference applies to an image's rows too, is the
// target's, over every row of a prompt chunk once the image's are in it.
// The blocks' q, k, attention output and MLP up projections are Q4_1, their
// v and MLP down Q8_0, as its mmproj stores them (DenseWeights::quantized),
// the rest bf16; activations bf16 between fp32 epilogues, the residual fp32.
// Its own kernels are shared/muse_glimmer_vision.metal's; its projections,
// LayerNorms and attention are the shared dense operators, as the other
// towers' are. The rows keep the reference's window order throughout, so a
// window block's attention is the dense attention of each window's run of
// rows, on views of them.
class MuseGlimmerVision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  // Throws unless `model` holds every weight of the tower its layout names.
  MuseGlimmerVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);
  MuseGlimmerVision(const MuseGlimmerVision &) = delete;
  MuseGlimmerVision &operator=(const MuseGlimmerVision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override { return arena_.allocatedBytes(); }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override { return maximumPatches_; }

  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;

private:
  // Where two tensors share one, the later's use begins after the earlier's
  // last (MuseGlimmerVision.cpp, scratchLayout).
  enum class Scratch : uint32_t {
    Patches,      // then the attention's output rows
    RopeCos,
    RopeSin,
    Hidden,
    Normalized,
    QueryKey,
    Values,       // then the projector's first rows
    Intermediate, // then the merger's input rows and the projector's second rows
    Count,
  };

  [[nodiscard]] const metal::MetalBuffer &scratch(Scratch tensor) const noexcept {
    return arena_[static_cast<uint32_t>(tensor)];
  }
  const metal::MetalBackend &backend_;
  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  DenseLinear dense_;
  ScratchArena arena_;
};

} // namespace splash::ops
