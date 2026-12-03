#pragma once

// MiniMax-H3-Image VAE decoder on the GPU: the official pipeline's decode step (diffusers 875373ac,
// modular_pipelines/minimax_h3_image/decoders.py:154-163, AutoencoderKLMiniMaxH3Image._decode with tiling,
// autoencoder_kl_minimax_h3_image.py:637-702,729-755). The latents are de-normalised (x std + mean, fp32), split into
// 256 px tiles (ImageTilePlan); each tile of TH x TW latents runs
//   embed (post_quant_conv folded into x_embedder) + 4 register tokens + 1 zero token ->
//   layers x [rms -> qkv (+ qk-norm, 2D RoPE on 32 of 64 dims) -> attention -> out (+ scale1, residual) ->
//             rms -> fc1 + SwiGLU -> fc2 (+ scale2, residual)] -> LayerNorm -> proj_out (768 = 3 x 16 x 16)
// in batches of the shared row's vaeBatch tiles, one command per batch. Each batch's command ends with the stitch of
// its tiles: a tile blends with the original (unblended) tiles above and to its left, so a tile's proj_out tokens are
// kept in a ring until the tile below it is stitched (one tile row plus one batch). Then ImageNet un-normalisation,
// clamp to [0, 1], x 255 and truncation to uint8. The linears are W8A8 (Hadamard + per-token int8) as the video
// decoder's, proj_out fp16; fp32 residual, norms and statistics. There is no compile-time tile cap.
#include "metal/abi/video/ImageABI.h"
#include "video/image/ImageTilePlan.hpp"
#include "video/metal/DeviceProfile.hpp"
#include "video/metal/Encoder.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace splash::video::image {

struct ImageVaeLayerWeights {
  // qkv / out / fc1 (gate | up) / fc2: int8 weight, its row scales, bias
  BufferView qkv, qkvScale, qkvBias, out, outScale, outBias, fc1, fc1Scale, fc1Bias, fc2, fc2Scale, fc2Bias;
  BufferView scale1, scale2, norm1, norm2;  // residual scales, RMSNorm weights
};

struct ImageVaeDecodeStats {
  double wallS = 0, gpuS = 0;
  int64_t nonfinite = 0;   // non-finite stitched values
  int32_t tiles = 0, commands = 0;
  double deviceMb = 0;
};

class ImageVaeDecoder {
public:
  // vaeDir: the entry's vae/ (image_vae_dec.bin, manifest_image_dec.json, install/image_recipe.py vae_units);
  // shared: the device's video row (device::selectProfile), copied: the decoder's values and kernels, but for its QKV
  // GEMM, the image's own image_vae_qkv_i8.
  ImageVaeDecoder(metal::MetalBackend &backend, const std::string &vaeDir, const device::Profile &shared);

  // latents: the normalised latents the denoiser ends with, fp32 in torch's order [24][latentHeight][latentWidth];
  // rgb: resized to (16 latentHeight) x (16 latentWidth) x 3 uint8, row-major RGB.
  void decode(const float *latents, int32_t latentHeight, int32_t latentWidth, std::vector<uint8_t> &rgb);

  [[nodiscard]] const ImageVaeDecodeStats &lastStats() const { return stats_; }

private:
  void load(const std::string &vaeDir);
  void rope(int32_t TH, int32_t TW);
  void producer(Encoder &e, const char *kernel, const metal::MetalBuffer &x, int32_t rows, int32_t K, int32_t groups,
                BufferView normWeight, BufferView normBias, BufferView signs, const metal::MetalBuffer &y);
  void gemm(Encoder &e, const char *kernel, device::Tile tile, int32_t swizzle, const BufferView &a, int32_t rows,
            int32_t N, int32_t K, BufferView w, BufferView scale, BufferView bias, const BufferView &y, int32_t ldo,
            BufferView aux, BufferView aux2);
  void glu(Encoder &e, int32_t rows, const ImageVaeLayerWeights &w);
  void attention(Encoder &e, int32_t tiles);
  void layer(Encoder &e, const ImageVaeLayerWeights &w, int32_t tiles);

  metal::MetalBackend &b_;
  device::Profile shared_;
  // globals: folded embedding, register tokens, final LayerNorm, proj_out, Hadamard signs (1024, 4096)
  BufferView embed_, embedBias_, registers_, lnWeight_, lnBias_, proj_, projBias_, signs1024_, signs4096_;
  std::vector<ImageVaeLayerWeights> layers_;
  std::vector<metal::MetalBuffer> regions_;
  std::array<float, H3_IMAGE_VAE_LATENT> latentMean_{}, latentStd_{};
  std::array<float, 3> pixelMean_{}, pixelStd_{};
  double ropeTheta_ = 100.0;
  int32_t batch_ = 1;                              // tiles per command
  int32_t S_ = H3_IMAGE_VAE_TILE_ROWS, Spad_ = 0;  // rows per tile of the current decode, padded to 32
  metal::MetalBuffer x_, a16_, o_, hidden_, aq_, sa_, q_, k_, v_, cos_, sin_, bad_, dummy_;
  ImageVaeDecodeStats stats_;
};

} // namespace splash::video::image
