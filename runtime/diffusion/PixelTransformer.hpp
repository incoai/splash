#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Block.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/Rotary.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash::diffusion {

// The frames of a patch that the checkpoint of such a decoder makes.
[[nodiscard]] uint32_t patchFrames(const model::SafetensorsCheckpoint &checkpoint);

// What MiniMax's pixel decoders run: a transformer whose rows are tokens, each
// a place of the latent that becomes a patch of pixels, and after those of a
// sequence its globals, which carry nothing of the latent: registers, and a
// row of zeros. Which rows make a sequence, and which attend which, is up to
// the decoder.
class PixelTransformer final {
public:
  // `blocks`: what its blocks' names begin with, before their number.
  PixelTransformer(metal::MetalBackend &backend, model::SsdReaders &readers,
                   std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint, const std::string &blocks);

  [[nodiscard]] const BlockShape &shape() const noexcept { return shape_; }
  [[nodiscard]] uint32_t globals() const noexcept { return static_cast<uint32_t>(globals_.size()) / shape_.hidden; }
  // The frames of a patch, [3 colors][patchFrames()][kPatch][kPatch].
  [[nodiscard]] uint32_t patchFrames() const noexcept { return patchFrames_; }

  // Writes the rows of a sequence whose tokens stand for `places` of a
  // normalized latent, [token][kLatentChannels].
  void embed(std::span<const float> places, float *rows) const;

  // Rows at `positions`, each from -1 to 1 on an axis, and 0 for a global,
  // whose residual and plan are the decoder's to set.
  [[nodiscard]] BlockRows rowsAt(std::span<const Position> positions) const;

  // The blocks, and the modulation of each.
  [[nodiscard]] BlockStack blocks() const;
  [[nodiscard]] const metal::MetalBuffer &layerScales(uint32_t block) const { return layerScales_[block]; }

  // Turns the rows of `count` tokens as they leave the blocks into patches,
  // from 0 to 255 but for what the model overshoots.
  void finish(const float *rows, uint32_t count, float *patches) const;

private:
  metal::MetalBackend *backend_;
  model::SsdReaders *readers_;
  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint_;
  uint32_t patchFrames_;
  uint32_t axes_;  // that a token has a position on: time where a patch has it, height and width
  BlockShape shape_;
  std::vector<BlockSource> sources_;
  std::vector<metal::MetalBuffer> layerScales_;  // each block's, as the gates of a modulation table of one class
  AffineMap embedding_;                          // a place of the normalized latent to its token's row
  AffineMap head_;                               // a standardized row to its patch
  std::vector<float> globals_;                   // [row][hidden]
};

} // namespace splash::diffusion
