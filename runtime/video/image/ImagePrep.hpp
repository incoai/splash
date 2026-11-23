#pragma once

// The request-constant inputs of the image DiT (text-to-image), from the text encoder's hidden states:
//   text     condition_proj + the 2-block token refiner + its final RMSNorm, bf16 [L][5376]: a copy of the refiner
//            part of model::Prep::run (video/model/Prep.mm), on the same prep kernels, without the runtime adapter's
//            LoRA (the image DiT has none), so its bytes equal Prep::run's for the same weights and hidden states
//   RoPE     bf16 [rows][96] of the layout's float32 positions, by model::Prep::rope
//   adaLN    per step: the blocks' tables (each block file's blocks.N.adaln.table, bf16 [T][3][6][5376] over the
//            installed timesteps) gathered into [50][3][6][5376], slots video 0 (the target), text 1, audio 2
//            (no rows use it) at the step's table row; the final layer's (adaln.safetensors adaln.image.final,
//            bf16 [T][2][5376]) into
//            [3][2][5376], every slot the step's row, since the official final layer depends on the timestep alone
//   noise    torch.randn((1, 24, 1, H / 16, W / 16)) from the request's TorchGenerator, patchified to rows
//            [(H / 32) (W / 32)][96], row-major over the patch grid, features (channel, dy, dx)
#include "video/image/ImageGeometry.hpp"
#include "video/image/ImageLayout.hpp"
#include "video/image/ImageSchedule.hpp"
#include "video/image/TorchGenerator.hpp"
#include "video/metal/Encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace splash::video::image {

inline constexpr int32_t kImageTextDim = 5120;  // the text encoder's hidden_states[50] width

// A text-to-image request's DiT inputs.
struct ImagePrepared {
  ImageGeometry geometry;
  ImageLayout layout;      // its slots are the DiT's per-row adaLN slots
  ImageSchedule schedule;
  std::vector<uint16_t> rope;       // bf16 [rows][96]
  std::vector<uint16_t> text;       // bf16 [textRows][5376]
  std::vector<uint16_t> adaBlocks;  // bf16 [steps][50][3][6][5376]
  std::vector<uint16_t> adaFinal;   // bf16 [steps][3][2][5376]
  std::vector<float> noise;         // [targetRows][96]: the target rows' initial latents

  [[nodiscard]] size_t adaBlocksPerStep() const;
  [[nodiscard]] size_t adaFinalPerStep() const;
};

// The rows [(H / 32)(W / 32)][96] of latents in torch's order [24][H / 16][W / 16], and back: features (channel, dy,
// dx), row-major over the patch grid (model::Prep::run's patchify of one frame).
[[nodiscard]] std::vector<float> rowsOfLatents(const ImageGeometry &geometry, const float *latents);
[[nodiscard]] std::vector<float> latentsOfRows(const ImageGeometry &geometry, const float *rows);

class ImagePrep {
public:
  // condition_proj and the token refiner of the DiT in ditDir (its prep.safetensors) on hidden fp32 [textRows][5120]
  // -> bf16 [textRows][5376]. textRows >= 1.
  [[nodiscard]] static std::vector<uint16_t> refineText(metal::MetalBackend &backend, const std::string &ditDir,
                                                        const float *hidden, int32_t textRows);
  // RoPE bf16 [rows][96] of the layout's positions (cast to float32).
  [[nodiscard]] static std::vector<uint16_t> rope(metal::MetalBackend &backend, const ImageLayout &layout);
  // The adaLN rows of every step from the tables: blockTables bf16 [50][T][3 x 6 x 5376], finalTable bf16
  // [T][2 x 5376], T = schedule.table.size(); 3 slots each.
  static void gatherAdaLn(const std::vector<uint16_t> &blockTables, const std::vector<uint16_t> &finalTable,
                          const ImageSchedule &schedule, std::vector<uint16_t> &adaBlocks,
                          std::vector<uint16_t> &adaFinal);
  // The same from the DiT in ditDir: the block files' tables and adaln.safetensors (its adaln.image.table must be
  // the schedule's table, bit for bit).
  static void readAdaLn(const std::string &ditDir, const ImageSchedule &schedule, std::vector<uint16_t> &adaBlocks,
                        std::vector<uint16_t> &adaFinal);
  // The target's initial noise: the generator's next draw of geometry.latentValues() values, patchified.
  [[nodiscard]] static std::vector<float> noise(TorchGenerator &generator, const ImageGeometry &geometry);
  // Every input of a text-to-image request on the DiT in ditDir, of its schedule: the layout of textRows text rows
  // and the noise of TorchGenerator(seed).
  [[nodiscard]] static ImagePrepared run(metal::MetalBackend &backend, const std::string &ditDir,
                                         const ImageSchedule &schedule, const ImageGeometry &geometry,
                                         const float *hidden, int32_t textRows, uint64_t seed);
};

} // namespace splash::video::image
