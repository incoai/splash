#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/LevelModulation.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::diffusion {

// Z-Image and Z-Image Turbo. Blocks of their own refine the prompt's rows, once,
// and at every step the output's, before the others run over the two as one
// sequence (diffusion/ZImageSequence.hpp).
class ZImageDenoiser final : public Denoiser {
public:
  ZImageDenoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                 std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint, std::span<const AdapterFile> adapters,
                 const AskedArithmetic &asked, bool ane, const std::optional<AneShare> &share);

  // Of Qwen3-4B's 36 layers.
  [[nodiscard]] std::vector<uint32_t> textLayers() const override { return {35}; }
  [[nodiscard]] uint64_t workingBytes(const Request &request) const override;
  [[nodiscard]] std::unique_ptr<Held> hold(const Sequence &sequence) override;
  void expect(std::span<const float> sigmas) override { levels_.expect(sigmas); }
  void forget(const model::SafetensorsCheckpoint &net) override;

private:
  class HeldPicture;
  // What the blocks of a step compute with at its noise level.
  struct Level final {
    BlockTables modulation;
    AffineMap output;
  };
  [[nodiscard]] uint32_t channels() const override;
  [[nodiscard]] uint32_t patch() const override;
  [[nodiscard]] Sequence sequenceOf(const Request &request, const metal::MetalBuffer &text,
                                    std::span<const Given> given) const override;
  [[nodiscard]] std::vector<float> rowsOf(const Latent &latent) const override;
  [[nodiscard]] Latent latentOf(std::span<const float> rows, const LatentSize &size) const override;
  // The module that modulates a step's block.
  [[nodiscard]] std::string modulationOf(size_t block) const;
  [[nodiscard]] std::vector<Level> loadLevels(std::span<const float> sigmas) const;
  // What the denoiser knows of each noise level.
  [[nodiscard]] std::vector<std::vector<float>> loadTimes(std::span<const float> sigmas) const;
  // Those of a ControlNet's blocks, which modulate their rows themselves.
  [[nodiscard]] Levels<BlockTables> &netLevels(const std::shared_ptr<const model::SafetensorsCheckpoint> &net,
                                               std::span<const BlockSource> blocks);
  // The prompt's rows as every step's blocks take them.
  [[nodiscard]] metal::MetalBuffer refinedPrompt(std::span<const Stretch> prompt, uint32_t rows,
                                                 const metal::MetalBuffer &angles) const;

  uint32_t refiners_ = 0;  // so many of a step's blocks refine the output
  Levels<Level> levels_{[this](std::span<const float> sigmas) { return loadLevels(sigmas); }};
  std::map<const model::SafetensorsCheckpoint *, Levels<BlockTables>> netLevels_;
};

} // namespace splash::diffusion
