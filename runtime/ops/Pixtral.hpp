#pragma once

#include "ops/DenseAttention.hpp"
#include "ops/Vision.hpp"

#include <array>

namespace splash::ops {

struct PixtralBlock final {
  metal::MetalBuffer attentionNorm, q, k, v, out, ffnNorm, gate, up, down;
};

struct PixtralWeights final {
  metal::MetalBuffer patches, inputNorm;
  std::array<PixtralBlock, 30> blocks;
  metal::MetalBuffer mergerNorm, merge, adaptIn, adaptOut;
};

class Pixtral final : public ImageEncoder {
public:
  static constexpr uint32_t patch = 14, maxSide = 110, hidden = 2048, intermediate = 6144, output = 3072;
  static uint64_t plannedArenaBytes(uint32_t maximumPatches) noexcept;
  Pixtral(metal::MetalBackend &backend, PixtralWeights weights, uint32_t maximumPatches);
  uint32_t maximumPatches() const noexcept override { return patches_; }
  uint64_t arenaBytes() const noexcept override { return bytes_; }
  [[nodiscard]] std::array<metal::MetalBuffer, 8> scratchBuffers() const noexcept;
  void initializeConstants() const noexcept;
  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;
  static void inject(metal::CommandGraph &graph, const metal::MetalBuffer &rows, const metal::MetalBuffer &streams,
                     uint32_t start, uint32_t count);

private:
  DenseLinear linear_;
  DenseAttention attention_;
  PixtralWeights weights_;
  uint32_t patches_;
  uint64_t bytes_ = 0;
  metal::MetalBuffer zeros_, residual_, norm_, q_, k_, v_, gate_, up_;
};

} // namespace splash::ops
