#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace splash::ops {

// A dense projection's bf16 weights [outputs][inputs] or, where its source quantizes any of them, the tensors its
// outputs are stacked of, in output order.
struct DenseWeights final {
  metal::MetalBuffer weight;
  metal::MetalBuffer bias;     // bf16, one per output; zeros for a projection stored without one
  metal::MetalBuffer scale{};  // bf16, one per output, which only ScaledResidual reads
  std::vector<QuantizedSegment> quantized{};  // in place of `weight`
  [[nodiscard]] bool isQuantized() const noexcept { return !quantized.empty(); }
};

// Each sum plus its bias is stored as bf16, as it is, through a GELU or times the SiLU of the gate the output holds, or
// added to the output's fp32 rows.
enum class DenseEpilogue : uint8_t { None, GeluTanh, GeluErf, SiluGated, Residual, ScaledResidual };

class DenseLinear final {
public:
  // The kernels' K chunk, and the columns of their widest tile.
  static constexpr uint32_t kInputMultiple = 128;
  static constexpr uint32_t kOutputMultiple = 128;

  explicit DenseLinear(const DeviceCapabilities &device) noexcept;

  // The kernel a projection runs; `format` is a GGUF_FMT_* of quantized weights, or kFloat32 for bf16 ones.
  [[nodiscard]] std::string kernel(uint32_t rows, uint32_t outputSize, uint32_t inputSize, DenseEpilogue epilogue,
                                   uint32_t format = QuantizedSegment::kFloat32) const;

  // The rows of input a projection of `rows` rows reads: whole row tiles.
  [[nodiscard]] static uint32_t paddedRows(uint32_t rows) noexcept;
  // Throws, naming `name`, unless the sizes are whole multiples and the buffers hold them. The weights' owner calls it
  // once, as add() does not check them.
  static void requireWeights(const DenseWeights &weights, uint32_t outputSize, uint32_t inputSize,
                             const std::string &name);
  // `input` must hold paddedRows(rows) rows. A row's bits depend neither on its neighbors nor on the tile.
  void add(metal::CommandGraph &graph, const DenseWeights &weights, uint32_t outputSize, uint32_t inputSize,
           const metal::MetalBuffer &input, const metal::MetalBuffer &output, uint32_t rows,
           DenseEpilogue epilogue = DenseEpilogue::None) const;

private:
  KernelCalibration calibration_;
};

} // namespace splash::ops
