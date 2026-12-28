#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <cstdint>

namespace splash::ops {

// The Pixtral vision tower: RMS norms, a gated SiLU and no biases or position table.
class PixtralVision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  PixtralVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);
  PixtralVision(const PixtralVision &) = delete;
  PixtralVision &operator=(const PixtralVision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override { return arena_.allocatedBytes(); }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override { return maximumPatches_; }

  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings, EncoderBlocks blocks) const override;

private:
  // Where two tensors share one, the later's use must begin after the earlier's last.
  enum class Scratch : uint32_t {
    Context,      // the patches, then the attention's output rows, then the merger's input rows
    RopeTable,
    Hidden,
    Normalized,   // at the end the merger's output rows
    Qkv,          // at the end the projector's first rows
    Intermediate,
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
