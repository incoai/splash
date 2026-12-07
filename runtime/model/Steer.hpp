#pragma once

// Directional activation steering (--steer): loads one or more steer_v1 or
// steer_v2 (CAST) `.safetensors` files, or legacy flat `.f32` vector files,
// resolves dimensions against the target model, and uploads FP32 GPU buffers
// for ops::Steer.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::metal {
class CommandGraph;
class MetalBackend;
class MetalBuffer;
} // namespace splash::metal

namespace splash::model {

// One --steer CLI entry: FILE[:scale=S,attn=A,ffn=F,norm=0|1,alpha=A,tau_shift=T].
struct SteerSpec final {
  std::filesystem::path path;
  std::optional<float> scale;
  std::optional<float> attn;
  std::optional<float> ffn;
  std::optional<bool> preserveNorm;
  std::optional<float> alpha;
  std::optional<float> tauShift;
  std::string digest;

  auto operator<=>(const SteerSpec &) const = default;
};

// Compiled GPU steering tables loaded onto the target backend.
struct SteerBank {
  virtual ~SteerBank() = default;
  [[nodiscard]] virtual uint32_t layers() const noexcept = 0;
  [[nodiscard]] virtual uint32_t hiddenSize() const noexcept = 0;
  virtual void addProject(metal::CommandGraph &graph, metal::MetalBuffer branch,
                          uint32_t rows, uint32_t layerIndex, bool attn) const = 0;
};

// Parses FILE[:scale=S,attn=A,ffn=F,norm=0|1,alpha=A,tau_shift=T]; throws
// std::invalid_argument on invalid syntax, modifiers, or non-finite values.
[[nodiscard]] SteerSpec parseSteerSpec(std::string_view spec);

// Validates file headers/dimensions against (layers, hiddenSize) and fills SHA-256 digests.
[[nodiscard]] std::vector<SteerSpec> resolveSteerSpecs(
    std::span<const SteerSpec> specs, uint32_t layers, uint32_t hiddenSize);

// Total GPU shared buffer bytes needed to load `specs` for (layers, hiddenSize).
[[nodiscard]] uint64_t steerImageBytes(
    std::span<const SteerSpec> specs, uint32_t layers, uint32_t hiddenSize);

// Uploads all steering buffers onto `backend` for runtime execution.
[[nodiscard]] std::shared_ptr<const SteerBank> loadSteerBank(
    metal::MetalBackend &backend, std::span<const SteerSpec> specs,
    uint32_t layers, uint32_t hiddenSize);

} // namespace splash::model
