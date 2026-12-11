#pragma once

// MiniMax-H3-Image's DiT forward: one latent frame, every query attending to every row (FastH3's dense attention).
// The rows are [text L | target], the target the trailing run of the image's patch grid. It is the dense
// FastH3 path of the video engine's Dit (video/stages/DenoisingStage.hpp) copied, since that Dit always builds the
// window softmax's table, which needs 3 latent frames or more, and keeps its block encoder private:
//   the constructor   the Dit's without the window table, the linear branch and runtime adapters; the tile map,
//                     the weight stream and the activation plan as the Dit builds them for FastH3
//   the blocks        the dense part of the Dit's FastH3 block (video/stages/FastH3Block.mm) on the same operators,
//                     with the shared row and the image's values over it (ditProfile, ImageProfile.hpp); fc2
//                     and fc1 + SwiGLU on that row with their own kernel and tile where the image row names one
//                     (fc2Profile, fc1Profile)
//   the forward       the Dit's for FastH3 rows without audio: embedding in packed order, the 50 blocks in tile
//                     order (block b + 1 encoded while block b runs), then the final layer with output head `step`
//                     in place of the DiT's video_out (ImageHeads)
// With the same weights, inputs, tile map and head, its velocities equal the Dit's byte for byte.
//
// The tile map: dense attention reads no tile but its row order (the order of the keys each query sums over and the
// 32-key blocks the int8 keys are scaled in); one latent frame of 4 x 4 x 4 cubes would give 16-row tiles, so the
// image runs 1 x 8 x 8 tiles (kImageVsaSpec): 64-row tiles, 8 x 8 patches each, 4 x 8 per key-scale block.
#include "metal/abi/video/Layout.h"
#include "video/image/ImageGeometry.hpp"
#include "video/image/ImageHeads.hpp"
#include "video/image/ImageProfile.hpp"
#include "video/metal/Encoder.hpp"
#include "video/model/DitWeights.hpp"
#include "video/model/MemoryPlan.hpp"
#include "video/model/WeightStream.hpp"
#include "video/ops/Geometry.hpp"
#include "video/ops/VsaAttention.hpp"
#include "video/ops/VsaTable.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace splash::video::image {

// One forward's timings (the video Dit's ForwardStats).
struct ForwardStats {
  double wallMs = 0, blocksSpanMs = 0, blocksGpuMs = 0;
  model::StreamStats stream;
  double deviceMb = 0;
};

// The image's tile map: 1 x 8 x 8 latent-token tiles, dense, sparsity 0.
inline constexpr ops::VsaSpec kImageVsaSpec{1, 8, 8, 0.0, true};

// The packed rows [text | target] as the request's preparation laid them out (borrowed while the DiT is built).
struct ImageDitInputs {
  int32_t textRows = 0;
  const uint8_t *slots = nullptr;  // [rows] adaLN slots (ImageLayout::slots): 1 text, 0 the target
  const uint16_t *rope = nullptr;  // bf16 [rows][96]
  const uint16_t *text = nullptr;  // bf16 [textRows][5376] refined text
};

class ImageDit final {
public:
  // The image's DiT: one latent frame of the geometry's patch grid, kImageVsaSpec's tile map. weights: a FastH3
  // DiT's (model::DitWeights::load of dit-image-<variant>/); heads and profile outlive the DiT; shared: the device's
  // video row (device::selectProfile), copied.
  ImageDit(metal::MetalBackend &backend, const ImageGeometry &geometry, const ImageDitInputs &inputs,
           std::unique_ptr<model::DitWeights> weights, const ImageHeads &heads, const ImageProfile &profile,
           const device::Profile &shared);
  // The same over the rows of a clip without audio (clip.audioRows 0) and a dense tile map of its own: the form the
  // byte-equality test runs against the video Dit on a 3-frame layout.
  ImageDit(metal::MetalBackend &backend, const ops::VideoGeometry &clip, const ops::VsaSpec &spec,
           const ImageDitInputs &inputs, std::unique_ptr<model::DitWeights> weights, const ImageHeads &heads,
           const ImageProfile &profile, const device::Profile &shared);
  ImageDit(const ImageDit &) = delete;
  ImageDit &operator=(const ImageDit &) = delete;

  // Step `step`'s forward (output head `step`). adaBlocks: bf16 [50][adaModalities][6][5376] of the step, adaFinal
  // bf16 [finalSlots][2][5376] (ImagePrepared's step slices); in: the target rows' latents fp32 [targetRows][96];
  // velocity: fp32 [targetRows][96].
  void forward(int32_t step, const uint16_t *adaBlocks, const uint16_t *adaFinal, const float *in, float *velocity,
               ForwardStats &stats);
  // Blocks per forward: all 50, or the first ones only (tests). A forward of fewer than 50 leaves the weight
  // stream's block sequence mid-way, so a streamed DiT runs one such forward.
  void setBlocks(int blocks) { blocks_ = blocks; }
  [[nodiscard]] const ops::SequenceLayout &layout() const { return layout_; }
  [[nodiscard]] int32_t targetRows() const { return layout_.frames * layout_.tokensPerFrame; }

  // The activation bytes (model::MemoryPlan) of an image request's DiT: what it allocates besides its weights.
  [[nodiscard]] static size_t activationBytes(const ImageGeometry &geometry, int32_t textRows);

private:
  // Weights bound for one block: resident buffers, or the streamed matrices of its slot.
  struct BlockBinding {
    const model::DitBlockWeights *w = nullptr;
    BufferView qkvg, out, fc1, fc2;
    BufferView qkfixWeight;  // set for QKFIX blocks
    BufferView qkfixSplit;
  };

  [[nodiscard]] BlockBinding residentBinding(int block) const;
  // Encodes block `block`, its kernels in order (the dense part of the Dit's FastH3 block).
  void encodeBlock(int block, const BlockBinding &weights, Encoder &e) const;
  [[nodiscard]] ops::VsaBuffers vsaBuffers() const;
  [[nodiscard]] ops::AttentionBuffers attentionBuffers() const;
  [[nodiscard]] ops::QkvTargets qkvTargets() const;

  metal::MetalBackend &backend_;
  ops::SequenceLayout layout_;
  std::unique_ptr<model::DitWeights> weights_;
  std::unique_ptr<ops::VsaTable> vsa_;
  std::unique_ptr<model::WeightStream> stream_;
  model::MemoryPlan plan_;
  const ImageHeads *heads_;
  const ImageProfile *profile_;
  device::Profile dit_;  // ditProfile(*profile_, shared): what the blocks' operators read
  device::Profile fc2_;  // fc2Profile(*profile_, shared): the fc2 gated residual's
  device::Profile fc1_;  // fc1Profile(*profile_, shared, rows): fc1 + SwiGLU's
  int blocks_ = H3_DIT_BLOCKS;
};

} // namespace splash::video::image
