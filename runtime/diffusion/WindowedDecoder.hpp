#pragma once

#include "diffusion/Latent.hpp"
#include "diffusion/PixelDecoder.hpp"
#include "diffusion/PixelTransformer.hpp"

namespace splash::diffusion {

// The decoder of Sol-H3-VAE, the video model's distilled into fewer blocks
// that run over the whole video at once. The latent goes in segments of 5
// frames, each with globals of its own. A token attends its window of 5 frames
// by 16 x 16 tokens, which every other block shifts by 2 frames and 8 x 8
// tokens and the video's borders cut off, and the globals of the segments its
// window lies in; those attend their segment.
//
// The rows of the whole video stay in memory, 8 KB each, and all else that a
// block computes for three segments at most: a window that starts in one
// segment ends in the next, so an update needs the queries, keys and values of
// its own segment and of its two neighbours.
class WindowedDecoder final : public PixelDecoder {
public:
  WindowedDecoder(metal::MetalBackend &backend, PixelTransformer transformer);
  void decode(const LatentView &latent, const Progress &progress, const Take &take) override;
  [[nodiscard]] uint32_t frames(uint32_t latentFrames) const noexcept override { return videoFrames(latentFrames); }

private:
  metal::MetalBackend *backend_;
  PixelTransformer transformer_;
};

} // namespace splash::diffusion
