#pragma once

// The scratch of Inkling-2-Mini's steps, and its bias tables.

#include "model/Inkling2Loop.hpp"
#include "model/QwenTarget.hpp"
#include "ops/RelativeAttention.hpp"

#include <cstdint>
#include <vector>

namespace splash::model {

// A step's scratch, bf16 rows of hiddenSize but for the fp32 residual and mixes. Mix, gate and attention tensors
// share one transient region; the gates' and the attention's counters stay zero between calls.
struct Inkling2LoopScratch final {
  metal::MetalBuffer stack;
  metal::MetalBuffer previous;
  metal::MetalBuffer residual;
  metal::MetalBuffer mixed;
  metal::MetalBuffer gateRows;
  metal::MetalBuffer keyInput;
  metal::MetalBuffer valueInput;
  metal::MetalBuffer keys;
  metal::MetalBuffer values;
  metal::MetalBuffer keyValues;
  metal::MetalBuffer keyTaps;
  metal::MetalBuffer valueTaps;
  metal::MetalBuffer convolvedKeys;
  metal::MetalBuffer convolvedValues;
  metal::MetalBuffer gateSums;
  metal::MetalBuffer gatedRows;
  metal::MetalBuffer gateSquares;
  metal::MetalBuffer gateCounters;
  metal::MetalBuffer tape;
  metal::MetalBuffer attentionCounters;
  metal::MetalBuffer biasTables;
  // The rows each plane of `stack` and `previous` holds.
  uint32_t planeRows = 0;
};

class Inkling2LoopSteps final {
public:
  Inkling2LoopSteps(const QwenTargetGeometry &geometry, const Inkling2LoopSchedule &schedule,
                    metal::MetalBackend &backend, uint32_t prefillChunks);
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const QwenTargetGeometry &geometry,
                                                           const Inkling2LoopSchedule &schedule,
                                                           uint32_t prefillChunks);
  [[nodiscard]] QwenTargetScratchBytes allocatedBytes() const noexcept;
  // writeConstants must run again once the buffers' memory came back (engine::ReleasableMemory).
  [[nodiscard]] std::vector<metal::MetalBuffer> buffers() const;
  void writeConstants(const Inkling2LoopWeights &weights);
  [[nodiscard]] const ops::RelativeAttentionBias &bias(uint32_t layer) const noexcept { return biases_[layer]; }

  [[nodiscard]] Inkling2LoopScratch prefillScratch(uint32_t index) const;
  [[nodiscard]] Inkling2LoopScratch verifyScratch() const;

  struct Placed final {
    metal::MetalBuffer Inkling2LoopScratch::*field;
    uint64_t rowBytes;
    uint64_t fixedBytes;
    bool carried;
    uint64_t offset;
  };

private:
  QwenTargetGeometry geometry_;
  metal::MetalBackend &backend_;
  uint32_t prefillChunks_ = 0;
  metal::MetalBuffer prefill_;
  metal::MetalBuffer decode_;
  std::vector<Placed> prefillTensors_;
  std::vector<Placed> decodeTensors_;
  // Views of the decode scratch's tables (writeConstants).
  std::vector<ops::RelativeAttentionBias> biases_;
};

} // namespace splash::model
