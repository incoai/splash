#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/LevelModulation.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace splash::diffusion {

// Qwen-Image-2.1. Its prompt, the pictures in it included, is at noise level 0
// at every step and attends no row of the output (diffusion/
// QwenImageSequence.hpp), so the first step alone runs it, and each block
// keeps the keys and values that the output's rows attend from then on.
class QwenImageDenoiser final : public Denoiser {
public:
  QwenImageDenoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                    std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
                    std::span<const AdapterFile> adapters, const AskedArithmetic &asked, bool ane,
                    const std::optional<AneShare> &share);

  [[nodiscard]] uint64_t workingBytes(const Request &request) const override;
  [[nodiscard]] std::unique_ptr<Held> hold(const Sequence &sequence) override;
  void expect(std::span<const float> sigmas) override;

private:
  class HeldPicture;
  // What the denoiser computes with at a noise level.
  struct Level final {
    metal::MetalBuffer modulation;  // of every block
    AffineMap output;
  };
  [[nodiscard]] uint32_t channels() const override;
  [[nodiscard]] Sequence sequenceOf(const Request &request, const metal::MetalBuffer &text,
                                    std::span<const Given> given) const override;
  [[nodiscard]] std::vector<float> rowsOf(const Latent &latent) const override;
  [[nodiscard]] Latent latentOf(std::span<const float> rows, const LatentSize &size) const override;
  // Of the prompt's keys and values that blocks keep.
  [[nodiscard]] uint64_t keyBytes(std::span<const BlockSource> blocks, uint32_t promptRows) const;
  [[nodiscard]] std::vector<Level> loadLevels(std::span<const float> sigmas) const;

  Levels<Level> levels_{[this](std::span<const float> sigmas) { return loadLevels(sigmas); }};
};

} // namespace splash::diffusion
