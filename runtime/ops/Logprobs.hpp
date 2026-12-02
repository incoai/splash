#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Logprobs.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace splash::ops {

// Extracted logprob result for a single vocabulary logit row (no dependency on
// model/Model.hpp so ops/ stays strictly below model/ in the layer graph).
struct LogprobRowResult final {
  float logprob = 0.0F;
  uint32_t topCount = 0;
  std::array<uint32_t, SPLASH_LOGPROBS_MAX_TOP> topTokens{};
  std::array<float, SPLASH_LOGPROBS_MAX_TOP> topLogprobs{};
};

// Phase 2 Metal GPU log_softmax + top-K extraction operator with a transparent
// exact FP64 CPU fallback when the loaded metallib does not include
// `decode_logprobs_rows` (e.g. precompiled Homebrew metallibs without Xcode).
class Logprobs final {
public:
  static constexpr const char *kKernelName = "decode_logprobs_rows";
  static constexpr uint32_t kThreadsPerGroup = 128;

  explicit Logprobs(metal::MetalBackend &backend);

  [[nodiscard]] bool gpuAvailable() const noexcept { return gpuAvailable_; }

  // Enqueues `decode_logprobs_rows` for `rowCount` rows into `graph`.
  // `rowIndices` and `selectedTokens` hold `rowCount` uint32_t entries;
  // `outputs` holds `rowCount` LogprobsRowOutput entries.
  void addRows(metal::CommandGraph &graph, const metal::MetalBuffer &logits,
               const metal::MetalBuffer &rowIndices,
               const metal::MetalBuffer &selectedTokens,
               const metal::MetalBuffer &outputs, uint32_t vocabulary,
               uint32_t rowCount, uint32_t topK) const;

  // Validates and unpacks one GPU LogprobsRowOutput. Returns an empty string on
  // success or a diagnostic message on non-finite logits.
  [[nodiscard]] static std::string decodeOutput(const LogprobsRowOutput &raw,
                                                uint32_t topK,
                                                LogprobRowResult &out);

  // Exact FP64 CPU fallback: computes log_softmax(logitsRow) at T=1.0 over all
  // finite logits (excluding -inf padding) and extracts selectedToken + topK.
  [[nodiscard]] static std::string extractCpu(std::span<const float> logitsRow,
                                              uint32_t selectedToken,
                                              uint32_t topK,
                                              LogprobRowResult &out);

private:
  bool gpuAvailable_ = false;
};

} // namespace splash::ops
