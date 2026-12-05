#pragma once

// A looped Qwen4's adapter, as Looped-Qwen4-35B-A3B's release ships it: a
// folder of loop_adapter_mlx.json, whose manifest withLoopAdapter
// (model/ModelDescriptor.hpp) reads into the layout's loop, and
// loop_adapter_mlx.safetensors, the weights of the steps
// Qwen4ExpTarget::addLoop runs in every pass after the first. On a row of
// the streams, each stream's values scaled to a reference stream's RMS
// (kernels/shared/loop_adapter.metal):
//  - the entry, at the loop's first layer, of the pass before's exit and the
//    streams that entered the loop's first pass (the anchor): the anchor
//    moved toward the exit's norm by the pass's state gate, plus, by its mix
//    gate, the projection of the exit's and the anchor's norms;
//  - a mixer before each of the loop's mixer layers: the streams scaled by
//    the pass's kappa, plus, by its gamma, the projection of the norm of the
//    pass before's exit.
// The norms (1 + w) and low-rank projections serve every pass; the gates are
// each pass's. They load as one image, loop/adapter.bin.

#include "metal/MetalBackend.hpp"
#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace splash::model {

struct Qwen4ExpLayout;

// The adapter's files in a folder: its manifest and weights.
inline constexpr std::string_view kLoopAdapterManifest = "loop_adapter_mlx.json";
inline constexpr std::string_view kLoopAdapterWeights = "loop_adapter_mlx.safetensors";

// Which pass's core exit streams LoopCD-Hidden contrasts the final pass's
// exit streams against: pass 0 (First) or pass T - 2 (Prev).
enum class LoopCdRef : uint8_t { First, Prev };

// Two gate vectors of a step, fp32 [streams][hidden]: an entry's state and
// mix gates, a mixer's kappa and gamma.
struct Qwen4LoopGates final {
  metal::MetalBuffer first;
  metal::MetalBuffer second;
};
// A mixer before weight layer `layer`: its norm and projection.
struct Qwen4LoopMixer final {
  uint32_t layer = 0;
  ops::NormWeights norm;
  ops::Projection down;
  ops::Projection up;
};
// A pass's gates: its entry's, then its mixers' in layer order.
struct Qwen4LoopPass final {
  Qwen4LoopGates entry;
  std::vector<Qwen4LoopGates> mixers;
};
struct Qwen4LoopWeights final {
  ops::NormWeights exitNorm;
  ops::NormWeights anchorNorm;
  // The entry's projection of the exit's norm, then the anchor's.
  ops::Projection entryDown;
  ops::Projection entryUp;
  std::vector<Qwen4LoopMixer> mixers;
  // Every pass after the first.
  std::vector<Qwen4LoopPass> passes;
  // The projections' rank, the rows between their two halves.
  uint32_t rank = 0;
};

// The adapter in `directory` for a looped `layout`, planned once; its image
// is written into `images` when opened.
class Qwen4LoopFiles final {
public:
  Qwen4LoopFiles(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                 const Qwen4ExpLayout &layout);
  [[nodiscard]] WeightFile open();

private:
  struct Planned {
    explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
    SafetensorsCheckpoint checkpoint;
    gguf::Image image;
  };
  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<Planned> planned_;
};

// The weights of the adapter's opened image, in the order planned.
[[nodiscard]] Qwen4LoopWeights readQwen4Loop(WeightFile &file, const Qwen4ExpLayout &layout);
// The bytes of the adapter's image (ModelSizing).
[[nodiscard]] uint64_t qwen4LoopImageBytes(const std::filesystem::path &directory, const Qwen4ExpLayout &layout);

} // namespace splash::model
