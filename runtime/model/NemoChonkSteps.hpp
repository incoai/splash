#pragma once

// The scratch of NemoChonk's steps beside the arenas'.

#include "model/NemoChonk.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <vector>

namespace splash::model {

// bf16 rows of the hidden size but where noted.
struct NemoChonkScratch final {
  metal::MetalBuffer streams;  // [streams][hidden] of NemoChonkSteps::streamElement
  // A block's sublayers, which the next block's mix adds to the streams.
  metal::MetalBuffer mixerOutput;
  metal::MetalBuffer ffnOutput;  // a mixture's shared expert first, which its routed ones' projection adds to
  metal::MetalBuffer routerInput;
  metal::MetalBuffer latentInput;   // [latent]
  metal::MetalBuffer routedOutput;  // [latent]
  metal::MetalBuffer positions;  // uint32 [selected]
  // Of a selection alone (ops::TokenIndexerRows): a prompt chunk's lie over its attention's rows.
  metal::MetalBuffer indexInput;
  metal::MetalBuffer queries;
  metal::MetalBuffer projected;
  metal::MetalBuffer scores;
};

class NemoChonkSteps final {
public:
  // For prefill commands of up to `prefillChunks` chunks; `tableRowBytes` is a streamed token table's row, else zero.
  NemoChonkSteps(const QwenTargetGeometry &geometry, metal::MetalBackend &backend, uint32_t prefillChunks,
                 uint64_t tableRowBytes);
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const QwenTargetGeometry &geometry, uint32_t prefillChunks,
                                                           uint64_t tableRowBytes);
  [[nodiscard]] QwenTargetScratchBytes allocatedBytes() const noexcept;
  [[nodiscard]] std::vector<metal::MetalBuffer> buffers() const;

  // A prompt's streams round to bf16 between layers, as Mistral's own do; a decode step would not be faster for it.
  [[nodiscard]] static constexpr ops::FloatOutput streamElement(bool decode) noexcept {
    return decode ? ops::FloatOutput::Float32 : ops::FloatOutput::BFloat16;
  }
  // `transient` views the arena's memory for a selection.
  [[nodiscard]] NemoChonkScratch prefillScratch(uint32_t index, const metal::MetalBuffer &transient) const;
  [[nodiscard]] NemoChonkScratch verifyScratch() const;
  // Of a streamed token table, the rows that one embedding reads, up to a chunk's, and the row of each token.
  struct TokenRows final {
    metal::MetalBuffer slots;
    metal::MetalBuffer rows;
  };
  [[nodiscard]] TokenRows tokenRows(uint32_t rows) const;

private:
  // `carried`: a group's chunks each hold their own rows, one chunk after another.
  struct Tensor final {
    metal::MetalBuffer NemoChonkScratch::*field;
    uint64_t rowBytes = 0;
    uint64_t fixedBytes = 0;
    bool carried = false;
    bool transient = false;
    uint64_t offset = 0;
  };
  // Places a decode step's tensors or those of a prompt command of `chunks` chunks, and adds them to `bytes`.
  [[nodiscard]] static std::vector<Tensor> place(const QwenTargetGeometry &geometry, bool decode, uint32_t chunks,
                                                 QwenTargetScratchBytes &bytes);

  metal::MetalBackend &backend_;
  uint32_t prefillChunks_ = 0;
  uint32_t storageRows_ = 0;
  uint64_t tableRowBytes_ = 0;
  QwenTargetScratchBytes bytes_;
  std::vector<Tensor> prefillTensors_;
  std::vector<Tensor> decodeTensors_;
  metal::MetalBuffer prefill_;
  metal::MetalBuffer decode_;
};

} // namespace splash::model
