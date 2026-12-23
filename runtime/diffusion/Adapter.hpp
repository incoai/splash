#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Request.hpp"
#include "diffusion/Weights.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace splash::diffusion {

// A module's weight, and its bias if it has one, that the CPU computes with;
// empty while it is not loaded.
struct Fp32Weights final {
  std::span<float> weight, bias;
};

// A stack of LoRA files over a model's blocks, whose projections must be made
// of whole modules, and over the modules of `fp32`, whose updates are added to
// them, now or once they are loaded (updateModules). A file names a module as
// ComfyUI does, after an optional "diffusion_model." or "transformer.", or as
// kohya's trainers do, with .lora_A/.lora_B (or .lora_down/.lora_up, or
// .lora.down/.lora.up) weights and an optional .alpha; a block's norms and the
// modules of `fp32` may also have a .diff to add to the weight and a .diff_b to
// the bias. `parts`: what other tools call a module, and the outputs that it is of
// one of the checkpoint's: a part of a projection, or all of a norm or of a module
// of `fp32`. `bf16Rows`: the blocks' (BlockShape). Any other tensor is refused, by
// name.
[[nodiscard]] std::vector<BlockAdapters> loadAdapters(metal::MetalBackend &backend, std::span<const AdapterFile> files,
                                                      const model::SafetensorsCheckpoint &checkpoint,
                                                      std::span<const BlockSource> blocks,
                                                      const std::map<std::string, Fp32Weights> &fp32,
                                                      const std::map<std::string, OutputRange> &parts = {},
                                                      bool bf16Rows = false);
// The same updates in int8, for the Neural Engine, of blocks that attend as
// SelfAttention: those that are in bf16 are rounded once more.
[[nodiscard]] std::vector<BlockAdapters> int8Adapters(metal::MetalBackend &backend,
                                                      std::span<const BlockAdapters> blocks);
// Adds what the files hold for the modules to them. loadAdapters has checked the
// files, with these modules among its own.
void updateModules(std::span<const AdapterFile> files, const model::SafetensorsCheckpoint &checkpoint,
                   const std::map<std::string, Fp32Weights> &fp32,
                   const std::map<std::string, OutputRange> &parts = {});
// The map of a layer around the blocks (loadMap), with what the files hold for
// it: loaded where it is used, as such layers can take half a gigabyte together.
[[nodiscard]] AffineMap loadLayer(const model::SafetensorsCheckpoint &checkpoint, std::span<const AdapterFile> files,
                                  const std::string &module, uint64_t outputs, uint64_t inputs,
                                  const std::map<std::string, OutputRange> &parts = {});
// The most `values` of any projection, which a block's workspace holds.
[[nodiscard]] uint32_t adapterValues(std::span<const BlockAdapters> blocks) noexcept;
// Those of one block, or none for a model without adapters.
[[nodiscard]] inline const BlockAdapters *adaptersOf(std::span<const BlockAdapters> blocks, size_t block) noexcept {
  return blocks.empty() ? nullptr : &blocks[block];
}

} // namespace splash::diffusion
