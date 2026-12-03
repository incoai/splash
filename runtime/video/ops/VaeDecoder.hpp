#pragma once

// Video VAE ViT decoder (36 layers, dim 2048) with VideoVAE.decode semantics: temporal clips of 5 latent frames + 2
// overlap tokens, 256 px tiles with >= 64 px overlaps. Per clip, batches of tile-clips (16 x 16 latent, 1797 rows each)
// run embed -> 36 x [rms -> qkv (+ qk-norm, RoPE) -> attention -> out (+ scale1, residual) -> rms -> fc1 + SwiGLU ->
// fc2 (+ scale2, residual)] -> LayerNorm -> proj_out, and one finish kernel stitches the clip's tiles, cross-fades with
// the previous clip and writes uint8 frames, all in one command. The host copies clip c - 1's frames while the GPU
// runs clip c. The layers' linears are W8A8 (Hadamard + per-token int8), proj_out fp16; fp32 residual, norms and
// statistics.
#include "metal/abi/video/Layout.h"
#include "video/metal/DeviceProfile.hpp"
#include "video/metal/Encoder.hpp"
#include "video/ops/Geometry.hpp"

#include <array>
#include <functional>

namespace splash::video::ops {

// The decoder's weights (the video model layer loads them).
struct VaeLayerWeights {
  // qkv / out / fc1 (gate | up) / fc2: int8 weight, its scales, bias
  BufferView qkv, qkvScale, qkvBias, out, outScale, outBias, fc1, fc1Scale, fc1Bias, fc2, fc2Scale, fc2Bias;
  BufferView scale1, scale2, norm1, norm2;  // residual scales, RMSNorm weights
};

struct VaeDecoderWeights {
  // folded post_quant_conv + x_embedder, register tokens, final LayerNorm, proj_out, RoPE table of a tile-clip,
  // Hadamard signs (2048, 8192)
  BufferView embed, embedBias, registers, lnWeight, lnBias, proj, projBias, cos, sin, signs2048, signs8192;
  std::array<VaeLayerWeights, H3_VAE_LAYERS> layers;
};

struct DecodeStats {
  double wallS = 0, gpuS = 0;
  int64_t nonfinite = 0;
  double deviceMb = 0;
  bool cancelled = false;  // decode stopped at a clip boundary; the frames are incomplete
};

class VaeDecoder {
public:
  // profile: the device's row (its vae* fields), which must outlive the decoder.
  VaeDecoder(metal::MetalBackend &backend, const device::Profile &profile, VaeDecoderWeights weights);

  // latents: de-normalised, time-padded fp32 [T][LH][LW][24]; frames: plan.outputFrames() x [H][W][3] uint8.
  // cancelled is asked before each temporal clip is encoded; once it returns true the decode waits for the clip in
  // flight and returns with stats.cancelled set.
  void decode(const float *latents, int32_t latentFrames, const VideoGeometry &geometry, const VaePlan &plan,
              uint8_t *frames, DecodeStats &stats, const std::function<bool()> &cancelled);

private:
  // A buffer of at least `bytes`, reallocated when smaller.
  void ensure(size_t bytes, metal::MetalBuffer &buffer, const char *what);
  void producer(Encoder &e, const char *kernel, const metal::MetalBuffer &x, int32_t rows, int32_t K, int32_t groups,
                BufferView normWeight, BufferView normBias, BufferView signs, const metal::MetalBuffer &y);
  void gemm(Encoder &e, const char *kernel, device::Tile tile, int32_t swizzle, const metal::MetalBuffer &a,
            int32_t rows, int32_t N, int32_t K, BufferView w, BufferView scale, BufferView bias,
            const metal::MetalBuffer &y, size_t yOffset, int32_t ldo, BufferView aux, BufferView aux2);
  void glu(Encoder &e, int32_t rows, const VaeLayerWeights &w);
  void attention(Encoder &e, int32_t tiles);
  void embed(Encoder &e, int32_t tiles, const int32_t *origins, int32_t latentFrames, int32_t LH, int32_t LW);
  void layer(Encoder &e, int l, int32_t tiles);
  void head(Encoder &e, int32_t tiles, size_t outRow0);

  metal::MetalBackend &b_;
  const device::Profile *profile_;
  VaeDecoderWeights w_;
  int32_t S_ = H3_VAE_TILE_ROWS, Spad_ = (H3_VAE_TILE_ROWS + 31) / 32 * 32;
  metal::MetalBuffer x_, a16_, o_, hidden_, aq_, sa_, q_, k_, v_;
  metal::MetalBuffer out_, latents_, bad_, dummy_;
  std::array<metal::MetalBuffer, 2> overlap_{}, stage_{};
};

} // namespace splash::video::ops
