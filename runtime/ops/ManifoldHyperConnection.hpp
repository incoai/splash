#pragma once

// Hyper-connections (kernels/shared/manifold_hyper_connection.metal): a
// residual of MHC_STREAMS parallel fp32 streams per row, which Hy4's layers
// mix (ops/Hy4Forward.hpp). The streams start as copies of the token's
// embedding (addInit).

#include "metal/CommandGraph.hpp"
#include "metal/abi/ManifoldHyperConnection.h"

#include <cstdint>

namespace splash::ops {

// MHC_STREAMS streams of `hidden` values per row, the Sinkhorn iterations of
// a mix's comb matrix, and the epsilons of its weights and of the RMS norms.
struct ManifoldHyperShape final {
  uint32_t hidden = 0;
  uint32_t iterations = 0;
  float hcEpsilon = 0.0f;
  float normEpsilon = 0.0f;
  [[nodiscard]] constexpr uint32_t width() const noexcept { return hidden * MHC_STREAMS; }
};

struct ManifoldHyperConnection final {
  // streams = fp32 [rows][MHC_STREAMS][hidden], each stream of a row a copy
  // of its embedding (bf16 [rows][hidden]).
  static void addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                      ManifoldHyperShape shape, uint32_t rows);
};

} // namespace splash::ops
