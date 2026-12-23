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

// Ideogram 4.6. The rows of its prompt, of its references and of the output are
// one sequence (diffusion/IdeogramSequence.hpp) in which all attend each other
// and take the same noise level's modulation, so every step runs them all.
class IdeogramDenoiser final : public Denoiser {
public:
  IdeogramDenoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                   std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
                   std::span<const AdapterFile> adapters, const AskedArithmetic &asked, bool ane,
                   const std::optional<AneShare> &share);

  [[nodiscard]] std::vector<uint32_t> textLayers() const override;
  [[nodiscard]] uint64_t workingBytes(const Request &request) const override;
  [[nodiscard]] std::unique_ptr<Held> hold(const Sequence &sequence) override;
  void expect(std::span<const float> sigmas) override { levels_.expect(sigmas); }
  void reorder(Stretch::Of of, std::span<float> values, uint32_t rows, bool out) const override;

private:
  class HeldPicture;
  // What the denoiser computes with at a noise level.
  struct Level final {
    BlockTables modulation;
    AffineMap output;
  };
  [[nodiscard]] uint32_t channels() const override;
  [[nodiscard]] Sequence sequenceOf(const Request &request, const metal::MetalBuffer &text,
                                    std::span<const Given> given) const override;
  [[nodiscard]] std::vector<float> rowsOf(const Latent &latent) const override;
  [[nodiscard]] Latent latentOf(std::span<const float> rows, const LatentSize &size) const override;
  void toCodec(std::span<float> latent) const override;
  [[nodiscard]] std::vector<Level> loadLevels(std::span<const float> sigmas) const;

  Levels<Level> levels_{[this](std::span<const float> sigmas) { return loadLevels(sigmas); }};
};

} // namespace splash::diffusion
