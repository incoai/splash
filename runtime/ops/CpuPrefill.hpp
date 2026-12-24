#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Linear.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace splash::ops {

// The CPU's share of a prompt chunk's attention input projections (q | k | v):
// the trailing output columns, which the matrix unit of the performance cores
// multiplies in FP16 (Accelerate's BNNSMatMul) in a host step while the GPU
// runs the leading ones beside it (metal::EventStep::beside). The CPU's
// columns then join the GPU's packed rows, before anything reads them.
//
// The input projection takes the share, not the output one: it holds two
// thirds of the attention's weights, so one step a layer moves the most work.
//
// The weights of the share are FP16 copies in memory of their own, dequantized
// by the GPU when the split is made; the GPU's planes stay as they are. The
// CPU reads a copy of the normalized rows and writes FP32 rows of its own,
// which a copy rounds into the BF16 output once.
//
// Nothing the CPU does wrong reaches the output: a product that fails or is
// not finite is computed again in FP32 in the same step, and the split stops
// for good, as it does once kSlowProducts in a row take longer than
// kSlowProduct (the GPU waited for them, and their values stand).
class CpuPrefill final {
public:
  // The least rows of a command it takes, and the share of the output columns
  // --cpu-prefill on gives the CPU.
  static constexpr uint32_t kMinimumRows = 1024, kMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
  // Past its best share the GPU waits for the CPU. On an 18-core M3 Pro Gemma 4
  // 26B-A4B reads twelve prompts of two agent loops, 166,706 tokens, beside the
  // Neural Engine's dense FFN in 1.7% less time at 0.15 and 1.0% less at 0.2;
  // cold prompts without the Neural Engine took 2.6% less at 0.2 and none at
  // 0.25.
  static constexpr double kShare = 0.15, kMostShare = 0.5;
  // --cpu-prefill auto, the default: kShare on the GPU it was measured beside,
  // for layers the split takes, and nothing elsewhere.
  static constexpr double kAuto = -1.0;
  // The share `asked` gives `layers` on `device`: 0 none.
  [[nodiscard]] static double shareFor(double asked, std::span<const Projection *const> layers,
                                       const DeviceCapabilities &device) noexcept;
  // The memory a split of `layers` holds (bytes()), which the engine's plan
  // counts; none for layers it does not take.
  [[nodiscard]] static uint64_t plannedBytes(std::span<const Projection *const> layers, double share) noexcept;

  // The performance cores of this Mac (hw.perflevel0.logicalcpu); 0 where it
  // names none.
  [[nodiscard]] static uint32_t performanceCores() noexcept;
  // Why the split does not take `layers`, or null when it does: unrotated
  // quantized projections without LoRA updates.
  [[nodiscard]] static const char *unsupported(std::span<const Projection *const> layers) noexcept;

  // The CPU takes about `share` of each projection's output columns, whole
  // tiles of them, in commands of kMinimumRows rows or more, on
  // SPLASH_CPU_PREFILL_WORKERS performance cores (1: they share one matrix
  // unit). `decode` plans the products with unit rows that read the weights.
  // Throws std::invalid_argument for layers it does not take or a share
  // outside (0, kMostShare].
  CpuPrefill(metal::MetalBackend &backend, const Linear &decode, std::span<const Projection *const> layers,
             double share);
  ~CpuPrefill();
  CpuPrefill(const CpuPrefill &) = delete;
  CpuPrefill &operator=(const CpuPrefill &) = delete;

  [[nodiscard]] bool takes(uint32_t rows) const noexcept;
  // Layer `layer`'s projection of `rows` plain rows of `input` into packed
  // rows of `output`, as Linear::addProjection writes them.
  void add(metal::CommandGraph &graph, const Linear &linear, uint32_t layer, metal::MetalBuffer input,
           metal::MetalBuffer output, uint32_t rows, LinearScratch scratch);

  // The bytes of the weights' copies and of the rows it reads and writes.
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  // The products the CPU computed, their time, and those computed again in
  // FP32.
  struct Served final {
    uint64_t products = 0, repeated = 0;
    double milliseconds = 0.0;
  };
  [[nodiscard]] Served served() const;
  [[nodiscard]] bool retired() const noexcept;
  [[nodiscard]] std::string reason() const;
  // Fails the next product, for tests.
  void failNext() noexcept;

private:
  struct Layer;
  struct State;
  std::vector<Layer> layers_;
  metal::MetalBuffer input_, output_;
  std::shared_ptr<State> state_;
  uint64_t bytes_ = 0;
};

} // namespace splash::ops
