#pragma once

#include "diffusion/Block.hpp"
#include "diffusion/Weights.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#include <memory>
#include <span>

namespace splash::diffusion {

// Runs a text's rows, fp32 [row][hidden], through blocks of their own, each row
// attending all and none modulated. A request does so once, so the weights stay
// no longer. `shape`: of the denoiser's blocks, which these are alike but for
// what they attend in; `adapters`: these blocks' first; `angles`: the rows', none
// for heads that do not rotate.
void refineText(metal::MetalBackend &backend, model::SsdReaders &readers,
                const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint,
                std::span<const BlockSource> blocks, std::span<const BlockAdapters> adapters, BlockShape shape,
                const metal::MetalBuffer &residual, const metal::MetalBuffer &angles = {});

} // namespace splash::diffusion
