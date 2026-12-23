#pragma once

#include "diffusion/Latent.hpp"
#include "diffusion/PixelDecoder.hpp"
#include "diffusion/PixelTransformer.hpp"

#include <cstdint>

namespace splash::diffusion {

// How a decoder covers time: in clips of `latents` latent frames, each `stride`
// of them after the one before. A latent frame decodes to `patchFrames` frames, of
// which it holds the last ones (diffusion/Latent.hpp), and a picture's to one.
struct ClipGeometry final {
  uint32_t latents, stride;
  uint32_t patchFrames;
  // The frames that so many latent frames hold.
  [[nodiscard]] constexpr uint32_t frames(uint32_t latentFrames) const noexcept {
    return patchFrames == 1 ? latentFrames : videoFrames(latentFrames);
  }
};

// The decoder of the autoencoder of MiniMax's video or picture model as
// released, which the size of its patches tells: the tokens of a tile of a clip
// (diffusion/Tiling.hpp) attend each other. Tiles and clips overlap, and each
// fades in linearly over those before it.
class TiledDecoder final : public PixelDecoder {
public:
  TiledDecoder(metal::MetalBackend &backend, PixelTransformer transformer);
  // A video of one latent frame decodes as the first of a stride's.
  void decode(const LatentView &latent, const Progress &progress, const Take &take) override;
  [[nodiscard]] uint32_t frames(uint32_t latentFrames) const noexcept override { return clip_.frames(latentFrames); }

private:
  metal::MetalBackend *backend_;
  PixelTransformer transformer_;
  ClipGeometry clip_;
};

} // namespace splash::diffusion
