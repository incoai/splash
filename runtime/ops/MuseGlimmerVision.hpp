#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <cstdint>

namespace splash::ops {

// Muse Glimmer 1.5's vision tower. Its rows keep the reference's window order, so that a window's attention runs on a
// view of consecutive rows.
class MuseGlimmerVision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  MuseGlimmerVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);
  MuseGlimmerVision(const MuseGlimmerVision &) = delete;
  MuseGlimmerVision &operator=(const MuseGlimmerVision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override { return arena_.allocatedBytes() + streamedBytes_; }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override { return maximumPatches_; }

  // Writes the projector's rows; the text model's norm of its input rows is still to be applied.
  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;

private:
  // Where two tensors share one, the later's use must begin after the earlier's last.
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
  // Consecutive page-table entries usually map to one extent.
  VisionStream::Opened opened_;
  uint64_t streamedBytes_ = 0;
  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  DenseLinear dense_;
  DenseAttention attention_;
  ScratchArena arena_;
};

} // namespace splash::ops
