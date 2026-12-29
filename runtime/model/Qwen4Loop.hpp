#pragma once

// A looped Qwen4's adapter: the gated projections of the pass before's exit that every pass after the first adds
// at the loop's entry and before each of its mixer layers (Qwen4ExpTarget::addLoop, kernels/shared/loop_adapter.metal).

#include "metal/MetalBackend.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string_view>
#include <vector>

namespace splash::model {

struct Qwen4ExpLayout;

inline constexpr std::string_view kLoopAdapterManifest = "loop_adapter_mlx.json";
inline constexpr std::string_view kLoopAdapterWeights = "loop_adapter_mlx.safetensors";

// fp32 [streams][hidden]: an entry's state and mix gates, or a mixer's kappa and gamma.
struct Qwen4LoopGates final {
  metal::MetalBuffer first;
  metal::MetalBuffer second;
};
// Before weight layer `layer`.
struct Qwen4LoopMixer final {
  uint32_t layer = 0;
  ops::NormWeights norm;
  ops::Projection down;
  ops::Projection up;
};
struct Qwen4LoopPass final {
  Qwen4LoopGates entry;
  std::vector<Qwen4LoopGates> mixers;
};
struct Qwen4LoopWeights final {
  ops::NormWeights exitNorm;
  ops::NormWeights anchorNorm;
  // Of the exit's norm, then the anchor's.
  ops::Projection entryDown;
  ops::Projection entryUp;
  std::vector<Qwen4LoopMixer> mixers;
  // Every pass after the first.
  std::vector<Qwen4LoopPass> passes;
};

// Opens the adapter and plans its image, checking its tensors against the layout. The function returned writes it.
[[nodiscard]] std::function<WeightFile()> planQwen4Loop(metal::MetalBackend &backend, WeightImages &images,
                                                        const std::filesystem::path &directory,
                                                        const Qwen4ExpLayout &layout);
// Reads in the order planned.
[[nodiscard]] Qwen4LoopWeights readQwen4Loop(WeightFile &file, const Qwen4ExpLayout &layout);
[[nodiscard]] uint64_t qwen4LoopImageBytes(const std::filesystem::path &directory, const Qwen4ExpLayout &layout);

} // namespace splash::model
