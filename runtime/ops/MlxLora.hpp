#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

// Factorized MLX LoRA: F32 xA and xAB, then BF16(scale*xAB), added to the
// base projection's already-rounded BF16 output. Scratch is one F32 rank
// tensor, reused for each disjoint part; no model/token allocation occurs.
void addLowRank(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                const metal::MetalBuffer &output, const metal::MetalBuffer &scratch,
                const Projection &projection, uint32_t rows, const metal::MetalBuffer &residual = {});

} // namespace splash::ops
