#pragma once

// A LoopRes adapter of the dense Qwen3.8-27B target, as Sabi-Noema-1.5's
// release ships it: a folder of adapter_config.json, whose manifest
// withLoopResAdapter (model/ModelDescriptor.mm) reads into the layout's
// LoopResConfig, and adapter.safetensors, the router's weights. The
// weights load as one image, loop/adapter.bin, in the order and the F32
// layout a GGUF's loopres tables hold them (QwenTargetWeightsBase::loopRes),
// so the route runs the same kernel whichever file the target came from.

#include "metal/MetalBackend.hpp"
#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>

namespace splash::model {

struct Qwen3_8Layout;

// The adapter's files in a folder: its manifest and weights.
inline constexpr std::string_view kLoopResManifest = "adapter_config.json";
inline constexpr std::string_view kLoopResWeights = "adapter.safetensors";

// The adapter in `directory` for a looped `layout`, planned once: every
// tensor its router reads, of the shape the layout's loop gives it, and no
// tensor it does not read. Its image is written into `images` when opened.
class Qwen3_8LoopFiles final {
public:
  Qwen3_8LoopFiles(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                   const Qwen3_8Layout &layout);
  // The routing weights' file: norm_key, norm_query, k_loop, rel_bias,
  // w_pseudo, every site's A_q then every site's B_q, F32.
  [[nodiscard]] WeightFile open();

private:
  struct Planned final {
    explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
    SafetensorsCheckpoint checkpoint;
    gguf::Image image;
  };
  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<Planned> planned_;
};

// The bytes of the adapter's image (ModelSizing).
[[nodiscard]] uint64_t qwen3_8LoopImageBytes(const std::filesystem::path &directory, const Qwen3_8Layout &layout);

} // namespace splash::model
