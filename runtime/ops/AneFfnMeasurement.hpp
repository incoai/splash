#pragma once

#include "ops/AneFfn.hpp"
#include "ops/AneFfnCalibration.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace splash::ops::ane_ffn {

// Times the split through the path that serves, overwriting `ffn` and `hidden`; a failed check throws ane::Refused.
class Measurement final {
public:
  Measurement(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
              const PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden,
              std::function<bool()> interrupted);

  // The GPU alone and full chunks at the two shares calibration fits, of `most` units at most, on layers spread over
  // the model; no mixer.
  [[nodiscard]] Timings timeWithin(uint32_t most);
  // Their full chunk on the GPU alone, once: enough to tell a time that load lengthened, and short on a slow GPU.
  [[nodiscard]] double alone();
  // The same at `aneUnits`, for ane_ffn::refit.
  [[nodiscard]] Timing time(uint32_t aneUnits);
  // The GPU alone at two row counts, and each one-step function of the program that serves the shares.
  [[nodiscard]] ChunkTimings chunks(AneFfn::Shares shares);
  // Per-layer GPU milliseconds of the ineligible (FFN-LoRA) layers in `layers` at kMaximumRows, or 0 when every layer
  // is eligible for the ANE split.
  [[nodiscard]] static double skippedLayer(metal::MetalBackend &backend, const Linear &linear,
                                           std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                                           const std::array<metal::MetalBuffer, 2> &hidden);

private:
  static constexpr uint32_t kRuns = 3;
  // Milliseconds a layer over the first `count`: the GPU's alone, `split`'s less `standIn`, or without it the ANE's.
  [[nodiscard]] double layer(std::span<const SwiGluProjections> layers, uint32_t count, uint32_t rows,
                             AneFfn *split = nullptr, std::optional<double> standIn = 0.0, uint32_t runs = kRuns);
  [[nodiscard]] double gpuPart(std::span<const SwiGluProjections> layers, AneFfn &split);
  // Layers spread over the model, the first and the last among them.
  [[nodiscard]] std::vector<SwiGluProjections> sampled() const;
  // load() makes the split `split` holds, one at a time.
  [[nodiscard]] Readers readers(std::span<const SwiGluProjections> layers, std::unique_ptr<AneFfn> &split);

  metal::MetalBackend &backend_;
  std::vector<SwiGluProjections> layers_;
  PrefillFfnBuffers ffn_;
  std::array<metal::MetalBuffer, 2> hidden_;
  std::function<bool()> interrupted_;
  const Linear linear_;
};

} // namespace splash::ops::ane_ffn
