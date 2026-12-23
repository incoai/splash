#pragma once

#include "diffusion/Arithmetic.hpp"
#include "diffusion/Block.hpp"
#include "diffusion/Weights.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <optional>
#include <span>

namespace splash::diffusion {

// Gives each of a denoiser's blocks what it attends in, and `shape` what any of
// them does: int8 in the blocks that their checkpoint marks for it, by a tensor
// .comfy_attention.config of the module that holds their queries, and bf16 in the
// others. Of what a request asks for, bf16 is for every block, and int8 for every
// one of a checkpoint that marks none. A GPU without matrix units attends in bf16
// whatever is asked.
void chooseAttention(const metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                     std::optional<Arithmetic> asked, std::span<BlockSource> blocks, BlockShape &shape);

// How many of the blocks attend in int8.
[[nodiscard]] size_t int8Attentions(std::span<const BlockSource> blocks) noexcept;

} // namespace splash::diffusion
