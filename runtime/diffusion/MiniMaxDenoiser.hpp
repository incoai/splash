#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Denoiser.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace splash::diffusion {

// MiniMax-H3 and MiniMax-H3-Image, whose checkpoints hold the same tensors but
// for the sound's. A refiner's blocks make the text's rows, once; every step
// then runs all rows of a request (diffusion/MiniMaxSequence.hpp) through the
// denoiser's.
class MiniMaxDenoiser final : public Denoiser {
public:
  MiniMaxDenoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
                  std::span<const AdapterFile> adapters, const AskedArithmetic &asked, bool ane,
                  const std::optional<AneShare> &share);

  [[nodiscard]] uint64_t workingBytes(const Request &request) const override;
  [[nodiscard]] size_t sparseSteps(const Request &request) const override;
  [[nodiscard]] std::unique_ptr<Held> hold(const Sequence &sequence) override;
  // Each step makes what its level needs, of maps that stay.
  void expect(std::span<const float>) override {}

private:
  class HeldVideo;
  // A stream's values to its rows, and its rows to the values of each head.
  struct Stream final {
    AffineMap in, out;
  };
  [[nodiscard]] uint32_t channels() const override;
  [[nodiscard]] LatentSize outputSize(const Request &request) const override;
  [[nodiscard]] Sequence sequenceOf(const Request &request, const metal::MetalBuffer &text,
                                    std::span<const Given> given) const override;
  // The output's sound and then its video or picture.
  [[nodiscard]] std::vector<float> rowsOf(const Latent &latent) const override;
  [[nodiscard]] Latent latentOf(std::span<const float> rows, const LatentSize &size) const override;
  // The rows of a request's sequence (diffusion/MiniMaxSequence.hpp).
  [[nodiscard]] uint32_t rowCount(const Request &request) const;
  // The text's rows in the blocks' width: projected, refined and normalized.
  [[nodiscard]] std::vector<float> refined(std::span<const float> states, uint32_t rows) const;
  [[nodiscard]] const Stream &streamOf(Stretch::Kind kind) const;

  Stream video_, audio_;  // without sound, empty maps
  std::vector<float> frequencies_, curve_, outputNorm_;
  AffineMap outputModulation_;
  std::vector<AffineMap> modulations_;  // a block's
};

} // namespace splash::diffusion
