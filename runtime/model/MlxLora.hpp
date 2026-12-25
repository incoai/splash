#pragma once

// Ordinary MLX Linear LoRA: original F32 factors, transposed into an owned
// weight image, attached to the target's existing projections. No base
// weight is merged, converted or requantized.

#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace splash::model {

struct Inkling2LoopLayout;
struct QwenHybridLayout;

inline constexpr std::string_view kLoraConfiguration = "adapter_config.json";
inline constexpr std::string_view kLoraWeights = "adapters.safetensors";

struct LoraAdapterInfo final {
  std::filesystem::path directory;
  uint32_t rank = 0;
  float scale = 0.0F;
  uint32_t moduleCount = 0;
  uint64_t imageBytes = 0;
  std::string configDigest, weightsDigest;
  std::array<int64_t, 5> configIdentity{}, weightsIdentity{};
};

enum class LoraTargetKind : uint8_t {
  MixerInput,
  MixerOutput,
  Key,
  Value,
};

// The source module's output columns in a fused mixer projection, or a
// separate attention projection (o_proj, or Inkling2Loop k_proj / v_proj).
struct LoraProjectionInfo final {
  std::string module;
  uint32_t layer = 0;
  uint32_t inputs = 0, outputs = 0, outputOffset = 0;
  LoraTargetKind targetKind = LoraTargetKind::MixerInput;
};

// Metadata-only plan, which rejects every unsupported, unmatched, aliased or
// incomplete tensor. A projection requires both original F32 factors.
[[nodiscard]] std::vector<LoraProjectionInfo> loraProjectionInfo(
    const SafetensorsCheckpoint &checkpoint, const QwenHybridLayout &layout, uint32_t rank);
[[nodiscard]] std::vector<LoraProjectionInfo> loraProjectionInfo(
    const SafetensorsCheckpoint &checkpoint, const Inkling2LoopLayout &layout, uint32_t rank);
[[nodiscard]] uint64_t loraImageBytes(const SafetensorsCheckpoint &checkpoint,
                                      const QwenHybridLayout &layout, uint32_t rank);
[[nodiscard]] uint64_t loraImageBytes(const SafetensorsCheckpoint &checkpoint,
                                      const Inkling2LoopLayout &layout, uint32_t rank);

class MlxLoraFiles final {
public:
  MlxLoraFiles(metal::MetalBackend &backend, WeightImages &images,
               const LoraAdapterInfo &adapter, const QwenHybridLayout &layout);
  MlxLoraFiles(metal::MetalBackend &backend, WeightImages &images,
               const LoraAdapterInfo &adapter, const Inkling2LoopLayout &layout);
  // Attach every validated factor and include its image in target files,
  // whose memory and identity the normal runtime owns and accounts.
  template <class Weights> void apply(Weights &weights);

private:
  struct Planned;
  metal::MetalBackend &backend_;
  WeightImages &images_;
  LoraAdapterInfo info_;
  std::shared_ptr<Planned> planned_;
};

} // namespace splash::model
