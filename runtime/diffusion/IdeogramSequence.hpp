#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/Sequence.hpp"

#include <cstdint>
#include <span>
#include <vector>

// What Ideogram 4.6's denoiser computes on the CPU around its blocks: the rows
// it runs over, a latent as rows, and what it knows of a noise level, of which
// diffusion/LevelModulation.hpp makes the rest.
namespace splash::diffusion {

// The rows of a request: [the prompt's tokens | its references | the output],
// all of which attend each other. A row of the output is a place of its latent,
// and one of a reference 2 x 2 places.
struct IdeogramSequence final : Sequence {
  // `references`: the latents of the pictures to edit, in order.
  IdeogramSequence(uint32_t tokens, std::span<const LatentSize> references, const LatentSize &output);
  [[nodiscard]] static constexpr uint32_t outputRows(const LatentSize &size) noexcept {
    return size.height * size.width;
  }
  [[nodiscard]] static constexpr uint32_t referenceRows(const LatentSize &size) noexcept {
    return size.height / 2 * (size.width / 2);
  }
};

// A latent between its autoencoder's statistics and the denoiser's own
// (kIdeogramLatentScales), in place.
void toIdeogramStatistics(std::span<float> latent);
void fromIdeogramStatistics(std::span<float> latent);

// A reference's latent as rows, [row][place of its 2 x 2][channel], where an
// output's have a place each (placesOf).
[[nodiscard]] std::vector<float> ideogramReferenceRows(std::span<const float> latent, const LatentSize &size);

// Orders the inputs of the layer that reads such rows, or the outputs of the one
// that makes them, as the rows have their values: the checkpoint lists them by
// the autoencoder's own places, 2 x 2 or 4 x 4 of 32 channels, and the rows by
// channel within each 2 x 2.
void orderInputs(AffineMap &layer);
void orderOutputs(AffineMap &layer);
// Brings rows of 128 or 512 values from the checkpoint's order to that one, or `out`
// of it.
void ideogramReorder(std::span<float> values, uint32_t rows, bool out);

// What the denoiser knows of a noise level: `projection` (`second`
// silu(`first` waves)), and a SiLU after it, of as many sines and cosines as
// `first` takes of the time, which runs from 0, all noise, to 1.
[[nodiscard]] std::vector<float> ideogramLevel(const AffineMap &first, const AffineMap &second,
                                               const AffineMap &projection, float sigma);

} // namespace splash::diffusion
